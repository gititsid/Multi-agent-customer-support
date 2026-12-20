let thread = null;
const chat = document.querySelector('#chat'),
  events = document.querySelector('#events'),
  tickets = document.querySelector('#tickets'),
  approval = document.querySelector('#approval');

function bubble(text, cls) {
  const d = document.createElement('div');
  d.className = 'bubble ' + cls;
  d.textContent = text;
  chat.append(d);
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
  if (!r.ok) throw Error(typeof j.detail === 'string' ? j.detail : 'Request failed');
  return j
}
async function refreshTickets() {
  const r = await fetch('/api/escalations');
  if (!r.ok) return;
  const rows = await r.json();
  if (!rows.length) return;
  tickets.replaceChildren();
  rows.forEach(t => {
    const d = document.createElement('div');
    d.className = 'ticket' + (t.priority === 'P1' ? ' p1' : '');
    const b = document.createElement('b');
    b.textContent = t.ticket + ' · ' + t.priority + ' · ' + t.reason + (t.order_id ? ' · ' + t.order_id : '') + ' · ' + t.status;
    const s = document.createElement('small');
    s.textContent = t.summary;
    d.append(b, s);
    tickets.append(d)
  })
}
async function refresh() {
  refreshTickets();
  if (!thread) return;
  const r = await fetch('/api/events/' + encodeURIComponent(thread));
  const rows = await r.json();
  events.replaceChildren();
  rows.forEach(x => {
    const d = document.createElement('div');
    d.className = 'event';
    const b = document.createElement('b');
    b.textContent = x.kind;
    const s = document.createElement('small');
    s.textContent = JSON.stringify(x.detail);
    d.append(b, s);
    events.append(d)
  })
}

function render(x) {
  thread = x.thread_id;
  if (x.status === 'approval_required') {
    const a = x.approval;
    approval.classList.remove('hidden');
    document.querySelector('#approvalText').textContent =
      a.type.toUpperCase() + ' · Order ' + a.order_id + ' · ₹' + Number(a.amount).toFixed(2) + '\n' + a.summary;
    bubble('Thanks. I have sent this ' + a.type + ' request to a human reviewer for approval.', 'ai')
  } else {
    approval.classList.add('hidden');
    bubble(x.answer, 'ai')
  }
  refresh()
}
document.querySelector('#form').addEventListener('submit', async e => {
  e.preventDefault();
  const input = document.querySelector('#question'),
    q = input.value.trim();
  if (!q) return;
  input.value = '';
  bubble(q, 'user');
  try {
    render(await post('/api/chat', {
      question: q,
      thread_id: thread
    }))
  } catch (err) {
    bubble('Error: ' + err.message, 'ai')
  }
});
async function decide(approved) {
  try {
    const r = await fetch('/api/approve', {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json'
      },
      body: JSON.stringify({
        thread_id: thread,
        approved
      })
    });
    const data = await r.json();
    if (!r.ok) throw Error(data.detail || 'Approval failed');
    render(data)
  } catch (err) {
    bubble('Error: ' + err.message, 'ai')
  }
}
document.querySelector('#yes').onclick = () => decide(true);
document.querySelector('#no').onclick = () => decide(false);
document.querySelector('#new').onclick = () => {
  thread = null;
  approval.classList.add('hidden');
  chat.replaceChildren();
  events.textContent = 'Agent events will appear here.';
  bubble('New case started. Enter an order number.', 'ai')
};
refreshTickets();