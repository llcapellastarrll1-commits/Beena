// شريط التنقل والروبوت المشتركان لكل صفحات بَيِّنَة: التعديل هنا فقط
(() => {
  const PAGES = [['home','الرئيسية'],['engine','المحرك الذكي'],['live','مساعد بَيِّنَة'],['monitor','المراقبة (محاكاة)'],['official','بيانات الإحصاء'],
    ['forecast','التنبؤ والموارد'],['explain','تفسير التنبؤ'],['history','الأنماط التاريخية'],['model','أداء النموذج'],['about','عن المنصة']];
  const engine = location.pathname.endsWith('engine.html');
  document.querySelector('header').innerHTML = '<div class="wrap"><a class="logo" href="index.html#home">بَيِّنَة</a><nav>' +
    PAGES.map(([k, v]) => k === 'engine' || k === 'live'
      ? `<a href="${k}.html"${location.pathname.endsWith(k + '.html') ? ' class="on" aria-current="page"' : ''}>${v}</a>`
      : `<a href="index.html#${k}">${v}</a>`).join('') + '</nav></div>';
  document.querySelector('header nav a.on')?.scrollIntoView({ block: 'nearest', inline: 'center' });

  // المستخدم الحالي. يظهر الخروج فقط عند تفعيل الدخول
  window.ME = fetch('/auth/me').then(r => { if (r.status === 401) location.replace('login.html'); return r.ok ? r.json() : null; }).catch(() => null);
  ME.then(u => { if (!u || u.local) return;
    const b = document.createElement('button'); b.type = 'button'; b.className = 'logout'; b.textContent = `خروج (${u.name})`;
    b.onclick = () => fetch('/auth/logout', { method: 'POST', headers: { 'content-type': 'application/json' }, body: '{}' }).finally(() => location.replace('login.html'));
    document.querySelector('header .wrap').append(b); });

  window.BOT_SVG = `<svg class="ag-bot" aria-hidden="true" viewBox="0 0 110 120">
    <rect x="28" y="70" width="48" height="40" rx="10" fill="#263C32"/><path d="M42 88l7 7 13-14" fill="none" stroke="#C5A878" stroke-width="4"/>
    <g class="head"><line x1="52" y1="18" x2="52" y2="8" stroke="#263C32" stroke-width="3"/><circle cx="52" cy="7" r="4" fill="#C5A878"/>
    <rect x="20" y="18" width="64" height="48" rx="16" fill="#B9CEC2" stroke="#263C32" stroke-width="3"/><rect x="28" y="28" width="48" height="26" rx="12" fill="#14251F"/>
    <g class="eyes" fill="#C5A878"><circle cx="42" cy="41" r="5"/><circle cx="62" cy="41" r="5"/></g></g>
    <g class="lens"><line x1="84" y1="88" x2="74" y2="100" stroke="#14251F" stroke-width="6" stroke-linecap="round"/>
    <circle cx="92" cy="78" r="13" fill="#ffffff99" stroke="#C5A878" stroke-width="4"/></g></svg>`;

  if (document.getElementById('byn-bot')) return;   // روبوت واحد فقط
  const bot = document.createElement('div');
  bot.id = 'byn-bot';
  bot.innerHTML = `<button aria-label="فتح مساحة وكيل بَيِّنَة" aria-expanded="false">${window.BOT_SVG}</button>`;
  document.body.appendChild(bot);
  const q = s => bot.querySelector(s);
  addEventListener('pointermove', e => {
    const r = q('svg').getBoundingClientRect(), dx = e.clientX - r.left - r.width / 2, dy = e.clientY - r.top - r.height / 3;
    const d = Math.hypot(dx, dy) || 1, x = dx / d, y = dy / d;
    q('.eyes').setAttribute('transform', `translate(${x * 6} ${y * 4})`);
    q('.head').setAttribute('transform', `rotate(${x * 9} 52 66)`);
    q('.lens').setAttribute('transform', `translate(${x * 7} ${y * 7})`);
  });
  // مساحة الوكيل: تفتح وتغلق فوق الصفحة الحالية
  const drawer = document.createElement('aside');
  drawer.id = 'ag-drawer'; drawer.hidden = true; drawer.setAttribute('aria-label', 'وكيل بَيِّنَة');
  drawer.innerHTML = '<div class="ag-head"><a href="live.html">صفحة الوكيل</a><button type="button">إغلاق</button></div><p class="ag-tip"></p><div></div>';
  document.body.appendChild(drawer);
  const tips = ['كل رقم له دليل: راجع «تفسير التنبؤ».', engine ? 'كل ما في هذه الصفحة محاكاة.' : 'صفحة الإحصاء رسمية وبقية الصفحات محاكاة.', 'غيّر السعة لتجربة سيناريو آخر.'];
  let i = 0, mounted = false;
  const toggle = open => {
    drawer.hidden = !open; q('button').setAttribute('aria-expanded', open); document.body.classList.toggle('ag-open', open);
    if (!open) return q('button').focus();
    drawer.querySelector('.ag-tip').textContent = tips[i++ % 3];
    if (!mounted) { mounted = true; ready().then(() => window.AgentUI.mount(drawer.lastElementChild)); }
    drawer.querySelector('button').focus();
  };
  let loading;
  const ready = () => window.AgentUI ? Promise.resolve() : loading ||= new Promise(done => {
    const sc = document.createElement('script'); sc.src = 'agent-ui.js'; sc.onload = done; document.head.appendChild(sc); });
  q('button').onclick = () => toggle(true);
  drawer.querySelector('button').onclick = () => toggle(false);
  addEventListener('keydown', e => { if (e.key === 'Escape' && !drawer.hidden) toggle(false); });
  // روبوت واحد ظاهر: يختفي العائم عندما تكون مساحة الوكيل أمام المستخدم
  addEventListener('DOMContentLoaded', () => document.querySelectorAll('[data-agent]').forEach(el => ready().then(() => {
    window.AgentUI.mount(el);
    new IntersectionObserver(([e]) => bot.style.visibility = e.isIntersecting ? 'hidden' : '', { threshold: .15 }).observe(el);
  })));
})();
