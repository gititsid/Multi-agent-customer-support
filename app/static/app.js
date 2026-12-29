let thread = null,
  customer = null, // the signed-in customer {customer_id, name}, or null for a guest
  turnLabels = [], // what started each turn, in order: {who: 'Customer' | 'Reviewer', text}
  pendingApproval = false,
  laterRefresh = null;
const chat = document.querySelector('#chat'),
  events = document.querySelector('#events'),
  tickets = document.querySelector('#tickets'),
  approval = document.querySelector('#approval'),
  picker = document.querySelector('#customer'),
  question = document.querySelector('#question');

function el(tag, cls, text) {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  if (text !== undefined) e.textContent = text;
  return e
}

// Knowledge answers end with the Sources block from format_sources in knowledge.py: one document per line,
// its sections indented below it.
const SOURCES = '\n\nSources:\n';

function bubble(text, cls) {
  const b = el('div', 'bubble ' + cls), i = text.lastIndexOf(SOURCES);
  if (i < 0) b.textContent = text;
  else {
    const src = el('div', 'sources');
    src.append(el('div', 'src-head', 'Sources'), ...text.slice(i + SOURCES.length).split('\n')
      .map(line => line.startsWith('  ') ? el('div', 'src-section', line.trim()) : el('div', 'src-doc', line)));
    b.append(text.slice(0, i), src)
  }
  chat.append(b);
  chat.scrollTop = chat.scrollHeight
}
async function post(url, data) {
  const r = await fetch(url, {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json'
    },
    body: JSON.stringify(data)
  });
  const j = await r.json();
  if (!r.ok) {
    const e = Error(typeof j.detail === 'string' ? j.detail : 'Request failed');
    e.status = r.status;
    throw e
  }
  return j
}
async function refreshTickets() {
  const r = await fetch('/api/escalations');
  if (!r.ok) return;
  const rows = await r.json();
  if (!rows.length) return;
  tickets.replaceChildren();
  rows.forEach(t => {
    const d = el('div', 'ticket' + (t.priority === 'P1' ? ' p1' : ''));
    d.append(el('b', '', t.ticket + ' · ' + t.priority + ' · ' + t.reason + (t.order_id ? ' · ' + t.order_id : '') + ' · ' + t.status),
      el('small', '', t.summary));
    tickets.append(d)
  })
}

// ---- Agent execution trace: events grouped into turns, each event as a readable step ----

// A chat turn starts by loading memory (or being blocked by the guardrail); an approval turn is one review step.
const TURN_START = new Set(['memory_loaded', 'guardrail_blocked', 'approval_decision']);
const AGENTS = {
  product: 'Knowledge agent', policy: 'Knowledge agent', general: 'Knowledge agent', order: 'Order agent',
  returns: 'Returns agent', escalation: 'Escalation agent', out_of_scope: 'Out-of-scope agent'
};
const ACTIONS = {
  status: 'Status check', list: 'Order list', cancel: 'Cancellation', modify_address: 'Address change', modify_pincode: 'Pin code change',
  modify_phone: 'Phone change', modify_product: 'Product change', modify_payment: 'Payment change', other: 'Other request'
};
const CLASSIFIERS = {decision: 'Decisions API', llm: 'LLM', default: 'fallback to general', list_choice: 'list number'};
const REQUESTS = {refund: 'Refund', cancel: 'Cancellation', modify: 'Order change'};
const SENT = {refund: 'the refund request for order ', cancel: 'the cancellation of order ', modify: 'the change to order '};
const NEEDS = {order_id: 'order ID', value: 'new value'};
const words = s => String(s ?? '').replace(/_/g, ' ');
const opened = v => v === true ? 'yes' : v === false ? 'sealed' : null;
const fmtMs = ms => ms < 1000 ? Math.round(ms) + ' ms' : (ms / 1000).toFixed(1) + ' s';
const plural = (n, one, many) => n + ' ' + (n === 1 ? one : many);

const signedIn = d => d.signed_in === undefined ? null : d.signed_in ? 'yes' : 'no (guest)';
const UNREADABLE = 'The message had something like an order ID that isn’t valid: asked the customer to check it';

// order_agent's lookup: by the order ID the customer gave, by their account, or not at all.
function orderStep(d) {
  const what = ACTIONS[d.action] || words(d.action);
  if (d.lookup === 'sign_in_required') return 'Guest asked for ' + what.toLowerCase() + ': asked to sign in';
  if (d.lookup === 'unreadable_order_id') return UNREADABLE;
  if (d.lookup === 'account' && d.action === 'list') {
    if (d.matches > 1) return 'Listed the customer’s ' + d.matches + ' recent orders';
    return d.matches === 1 ? 'Only one order on the account: showed ' + d.order_id : 'No orders on the account'
  }
  if (d.lookup === 'account') {
    if (d.matches > 1) return 'Listed ' + d.matches + ' matching orders and asked which one';
    if (d.matches === 1) return 'Picked ' + d.order_id + ' from the account: ' + what.toLowerCase();
    return d.order_id ? 'No order allows this: explained it for ' + d.order_id : 'No matching order on the account'
  }
  if (!d.order_id) return 'No order ID yet: asked the customer for it';
  if (!d.found) return 'Order ' + d.order_id + ' not found' + (d.signed_in ? ' on this account' : '');
  return what + ' for ' + d.order_id
}

// returns_agent: a return by the order ID the customer gave, or by their recent deliveries.
function returnStep(d) {
  if (d.status === 'sign_in_required') return 'Guest asked for a return: asked to sign in';
  if (d.status === 'unreadable_order_id') return UNREADABLE;
  if (d.status === 'not_found') return 'Order ' + d.order_id + ' not found on this account';
  if (d.lookup === 'account') {
    if (d.status === 'listed') return 'Listed ' + d.matches + ' orders that can be returned and asked which one';
    if (d.status === 'no_orders') return 'No orders on the account';
    return (d.matches === 1 ? 'Picked ' + d.order_id + ' from the account'
      : 'No order can be returned: checked ' + d.order_id) + ': ' + words(d.status)
  }
  return (d.order_id ? d.order_id + ': ' : '') + words(d.status)
}

function describe(kind, d) {
  switch (kind) {
    case 'memory_loaded': {
      const fields = d.fields || [], notes = d.notes || 0;
      return {
        title: 'Load memory', cls: 'memory',
        text: fields.length || notes ? 'Profile: ' + plural(fields.length, 'field', 'fields') + ', ' + plural(notes, 'note', 'notes') : 'Profile empty',
        facts: [['fields', fields.map(words).join(', ')], ['summary', d.has_summary ? 'yes' : null]]
      };
    }
    case 'router':
      return {
        title: 'Router', cls: 'router', text: words(d.intent) + ' → ' + (AGENTS[d.intent] || 'Knowledge agent'),
        facts: [['via', (CLASSIFIERS[d.classifier] || d.classifier) + ' · ' + fmtMs(d.classify_ms)],
          ['signed in', signedIn(d)],
          ['action', ACTIONS[d.order_action]], ['order', d.order_id], ['topic', d.topic],
          ['about earlier order', d.earlier_order ? (d.same_order ? 'yes' : 'no') + ' (' + d.earlier_order + ')' : null],
          ['reason', words(d.return_reason || d.escalation_reason)], ['opened', opened(d.opened)],
          ['pending question', d.awaiting_need ? (d.answers_last_question ? 'answered with ' + NEEDS[d.awaiting_need] : 'new request') : null],
          ['new value', d.has_new_value ? 'found' : null],
          ['profile', (d.profile_fields || []).map(words).join(', ')], ['personal fact', d.personal_fact ? 'yes' : null]]
      };
    case 'router_fallback':
      return {
        title: 'Router fallback', cls: 'warn',
        text: d.error_type === 'decision_deferred' ? 'Decisions API deferred to the LLM (low confidence or order change)' : d.error_type + ': ' + d.message
      };
    case 'knowledge_agent': {
      const ps = d.passages || [], docs = new Set(ps.map(p => p.title)).size,
        searched = d.searched ?? !(d.intent === 'general' && d.topic === 'none'); // older events have no `searched`
      return {
        title: 'Knowledge agent', cls: 'agent',
        text: !searched ? 'No knowledge-base search: answered from memory and the recent conversation'
          : ps.length ? 'Retrieved ' + plural(ps.length, 'passage', 'passages') + ' from ' + plural(docs, 'document', 'documents')
          : 'Nothing retrieved from ' + d.source,
        facts: [['topic', d.topic], ['query', d.query_rewritten ? 'rewritten' : null]],
        note: d.query_rewritten && d.search_query ? 'Search query: ' + d.search_query : ''
      };
    }
    case 'query_rewrite_fallback':
      return {title: 'Query rewrite fallback', cls: 'warn', text: 'Searched with the message as written. ' + d.error_type + ': ' + d.message};
    case 'order_agent':
      return {title: 'Order agent', cls: 'agent', text: orderStep(d), facts: [['signed in', signedIn(d)]]};
    case 'returns_agent':
      return {
        title: 'Returns agent', cls: 'agent', text: returnStep(d),
        facts: [['reason', words(d.reason)], ['opened', opened(d.opened)], ['rule', words(d.code)], ['signed in', signedIn(d)]]
      };
    case 'out_of_scope':
      return {title: 'Out-of-scope agent', cls: 'agent', text: 'Fixed reply, no LLM call'};
    case 'escalation_created':
    case 'escalation_updated':
      return {
        title: 'Escalation agent', cls: 'escalation', text: (kind === 'escalation_created' ? 'Opened' : 'Updated') + ' ticket ' + d.ticket,
        facts: [['priority', d.priority], ['reason', words(d.reason)], ['order', d.order_id]]
      };
    case 'escalation_offered':
      return {
        title: 'Escalation agent', cls: 'escalation', text: 'Customer disputed the answer: offered a ticket',
        facts: [['reason', words(d.reason)], ['order', d.order_id]]
      };
    case 'approval_decision':
      return {title: 'Human review', cls: d.decision === 'approved' ? 'ok' : 'warn', text: (REQUESTS[d.type] || words(d.type)) + ' for ' + d.order_id + ': ' + words(d.decision)};
    case 'guardrail_blocked':
      return {title: 'Guardrail', cls: 'error', text: 'Blocked: ' + d.reason};
    case 'memory_updated': {
      const fields = d.fields || [];
      return {
        title: 'Memory update', cls: 'memory', note: 'Background task after the reply',
        text: [fields.length ? 'Saved ' + fields.map(words).join(', ') : '', d.summary ? 'summary updated' : ''].filter(Boolean).join(' · ') || 'No changes',
        facts: [['notes', d.notes], ['LLM call', d.llm ? 'yes' : 'no']]
      };
    }
    case 'memory_error':
      return {title: 'Memory update failed', cls: 'warn', text: d.error_type + ': ' + d.message, note: 'Background task after the reply'};
    case 'error':
      return {title: 'Error', cls: 'error', text: d.error_type + ': ' + d.message};
    default:
      return {title: words(kind)};
  }
}

function stepItem(s, meta, raw) {
  const li = el('li', 'step ' + (s.cls || '')),
    head = el('div', 'step-head');
  head.append(el('span', 'step-title', s.title), el('span', 'step-meta', meta || ''));
  li.append(head);
  if (s.text) li.append(el('div', 'step-text', s.text));
  const facts = (s.facts || []).filter(([, v]) => v !== null && v !== undefined && v !== '' && v !== 'none');
  if (facts.length) {
    const box = el('div', 'facts');
    facts.forEach(([k, v]) => {
      const f = el('span', 'fact');
      f.append(el('b', '', k), document.createTextNode(String(v)));
      box.append(f)
    });
    li.append(box)
  }
  if (s.note) li.append(el('div', 'step-note', s.note));
  if (raw) {
    const d = el('details');
    d.append(el('summary', '', 'raw event'), el('pre', '', JSON.stringify(raw.detail, null, 2)));
    li.append(d)
  }
  return li
}

function turnCard(rows, i, last) {
  const card = el('div', 'turn'),
    head = el('div', 'turn-head'),
    label = turnLabels[i],
    start = new Date(rows[0].created_at);
  head.append(el('span', '', 'Turn ' + (i + 1)), el('span', '', start.toLocaleTimeString()));
  card.append(head);
  if (label) card.append(el('div', 'turn-label', label.who === 'Customer' ? '“' + label.text + '”' : 'Reviewer ' + label.text));
  const list = el('ol', 'steps');
  rows.forEach(x => {
    const ms = new Date(x.created_at) - start;
    list.append(stepItem(describe(x.kind, x.detail || {}), ms > 0 ? '+' + fmtMs(ms) : '', x))
  });
  if (last && pendingApproval) {
    list.append(stepItem({title: 'Human review', cls: 'approval pending', text: 'Paused: waiting for a reviewer to approve or reject'}))
  }
  card.append(list);
  return card
}

function renderTrace(rows) {
  const turns = [];
  rows.forEach(x => {
    if (!turns.length || TURN_START.has(x.kind)) turns.push([]);
    turns[turns.length - 1].push(x)
  });
  if (!turns.length) return;
  events.replaceChildren(...turns.map((t, i) => turnCard(t, i, i === turns.length - 1)));
  events.scrollTop = events.scrollHeight
}

async function refresh() {
  refreshTickets();
  const t = thread;
  if (!t) return;
  const r = await fetch('/api/events/' + encodeURIComponent(t));
  if (!r.ok || t !== thread) return;
  renderTrace(await r.json())
}

function render(x) {
  thread = x.thread_id;
  pendingApproval = x.status === 'approval_required';
  if (pendingApproval) {
    const a = x.approval;
    approval.classList.remove('hidden');
    document.querySelector('#approvalText').textContent =
      a.type.toUpperCase() + ' · Order ' + a.order_id + ' · ₹' + Number(a.amount).toFixed(2) + '\n' + a.summary;
    // Name the order: when the bot picked it from the customer's account, they never typed its ID.
    bubble('Thanks. I have sent ' + (SENT[a.type] || 'this request for order ') + a.order_id +
      ' to a human reviewer for approval.', 'ai')
  } else {
    approval.classList.add('hidden');
    bubble(x.answer, 'ai')
  }
  refresh();
  // Memory is updated in a background task after the reply, so look again shortly.
  clearTimeout(laterRefresh);
  laterRefresh = setTimeout(refresh, 3000)
}

// A failed request leaves no trace events unless the server ran the turn (500 on a known thread).
function forgetLabel(err) {
  if (err.status !== 500 || !thread) turnLabels.pop()
}

document.querySelector('#form').addEventListener('submit', async e => {
  e.preventDefault();
  const input = document.querySelector('#question'),
    q = input.value.trim();
  if (!q) return;
  input.value = '';
  bubble(q, 'user');
  turnLabels.push({who: 'Customer', text: q});
  try {
    render(await post('/api/chat', {
      question: q,
      thread_id: thread
    }))
  } catch (err) {
    if (err.status === 403) {
      // Someone else signed in (for example in another tab): show who that is and start a case of their own.
      await loadSession();
      startNewCase(err.message);
      return
    }
    forgetLabel(err);
    bubble('Error: ' + err.message, 'ai')
  }
});
async function decide(approved) {
  turnLabels.push({who: 'Reviewer', text: approved ? 'approved' : 'rejected'});
  try {
    render(await post('/api/approve', {
      thread_id: thread,
      approved
    }))
  } catch (err) {
    forgetLabel(err);
    bubble('Error: ' + err.message, 'ai')
  }
}
document.querySelector('#yes').onclick = () => decide(true);
document.querySelector('#no').onclick = () => decide(false);

// ---- Demo sign-in: the server keeps the customer in a signed cookie; each conversation belongs to one sign-in ----

function greeting(isNew) {
  const start = isNew ? 'New case started. ' : 'Welcome! ';
  if (customer) return start + 'Signed in as ' + customer.name + '. Try “Where is my order?”.';
  return start + (isNew ? 'Enter an order number, or sign in to see your own orders.'
    : 'Try “Where is BO-100004?” or “What is the return window?”. To see your own orders, or to cancel, change or ' +
      'return one, sign in with the “Signed in as” menu.')
}

function showMode() {
  picker.value = customer ? customer.customer_id : '';
  question.placeholder = customer ? 'Ask “Where is my order?”...' : 'Ask about BO-100004...'
}

async function loadSession() {
  const r = await fetch('/api/session');
  if (!r.ok) return;
  const s = await r.json();
  customer = s.customer_id ? s : null;
  showMode()
}

function startNewCase(message) {
  thread = null;
  turnLabels = [];
  pendingApproval = false;
  clearTimeout(laterRefresh);
  approval.classList.add('hidden');
  chat.replaceChildren();
  events.textContent = 'Agent events will appear here.';
  showMode();
  bubble(message || greeting(true), 'ai')
}

// A conversation belongs to whoever started it, so changing who is signed in always starts a new case.
picker.addEventListener('change', async () => {
  try {
    const s = await post('/api/session', {customer_id: picker.value || null});
    customer = s.customer_id ? s : null;
    startNewCase()
  } catch (err) {
    await loadSession();
    startNewCase('Could not change who is signed in: ' + err.message)
  }
});
document.querySelector('#new').onclick = () => startNewCase();

(async () => {
  const r = await fetch('/api/customers');
  if (r.ok) (await r.json()).forEach(c => {
    const o = el('option', '', c.name);
    o.value = c.id;
    picker.append(o)
  });
  await loadSession();
  if (!thread) {
    chat.replaceChildren();
    bubble(greeting(false), 'ai')
  }
})();
refreshTickets();
