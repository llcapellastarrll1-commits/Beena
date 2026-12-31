document.getElementById('login').onsubmit = async e => {
  e.preventDefault();
  const f = e.target, b = f.querySelector('button'), err = document.getElementById('err');
  b.disabled = true; err.textContent = '';
  try {
    const r = await fetch('/auth/login', { method: 'POST', headers: { 'content-type': 'application/json' },
      body: JSON.stringify({ name: f.name.value, password: f.password.value }) });
    if (r.ok) return location.replace('index.html#home');
    const d = await r.json().catch(() => ({}));
    err.textContent = typeof d.detail === 'string' ? d.detail : 'تعذر الدخول';
  } catch (x) { err.textContent = 'تعذر الاتصال بالخادم'; }
  b.disabled = false;
};
