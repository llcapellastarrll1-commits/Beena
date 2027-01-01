// حضور وكيل بَيِّنَة: حالة وأدوات واتصال وسجل. لا يستدعي LLM أبداً من تلقاء نفسه.
window.AgentUI = window.AgentUI || (() => {
  const STATES = { idle: ['Idle', 'خامل'], ready: ['Ready', 'جاهز'], processing: ['Processing', 'ينفذ طلباً'],
    analyzing: ['Analyzing', 'يحلل'], completed: ['Completed', 'اكتمل'], error: ['Error', 'تعذر'] };
  const esc = s => String(s).replace(/[&<>"]/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));
  const stages = new Set();
  let state = 'idle', note = '', info = null, checking = null;
  const read = () => { try { return JSON.parse(sessionStorage.getItem('beena-log')) || []; } catch (e) { return []; } };
  let entries = read();

  function paint(el) {
    el.dataset.state = state;
    el.querySelector('.ag-state').textContent = `${STATES[state][0]} · ${STATES[state][1]}`;
    el.querySelector('.ag-note').textContent = note;
    el.querySelector('.ag-log').innerHTML = entries.length
      ? entries.map(e => `<li class="${e.ok ? '' : 'bad'}"><time>${e.time}</time>${esc(e.text)}</li>`).join('')
      : '<li class="empty">لا يوجد نشاط بعد. يظهر هنا ما يُنفَّذ فعلاً فقط.</li>';
    if (!info) return;
    el.querySelector('.ag-conn').innerHTML = info.checks.map(([n, ok, d]) => `<li class="${ok}"><i></i><span>${n}</span><em>${d}</em></li>`).join('');
    el.querySelector('.ag-tools').innerHTML = info.tools.map(t => `<li title="${esc(t.name)}">${esc(t.description)}</li>`).join('') || '<li>تظهر عند اتصال الخادم</li>';
  }
  const all = () => stages.forEach(paint);
  function set(s, n = '') { state = s; note = n; all(); }
  function log(text, ok = true) {
    entries = [{ text, ok, time: new Date().toLocaleTimeString('en-GB') }, ...entries].slice(0, 20);
    try { sessionStorage.setItem('beena-log', JSON.stringify(entries)); } catch (e) {}
    all();
  }

  async function json(path, body) {
    const r = await fetch(path, body ? { method: 'POST', headers: { 'content-type': 'application/json' }, body: JSON.stringify(body) } : {});
    if (!r.ok) throw new Error(r.status);
    return r.json();
  }
  async function check() {   // اختبار فعلي للمحركات. لا شيء يظهر «متصل» قبل نجاحه
    try {
      const [s, tools] = await Promise.all([json('/status'), json('/agent/tools')]);
      const tests = [['محرك الازدحام', 'predict_crowd'], ['كشف الحركة غير المعتادة', 'detect_anomalies'], ['محرك الموارد', 'optimize_resource_allocation']];
      const checks = await Promise.all(tests.map(([n, t]) => json('/tools/' + t, { at: s.now })
        .then(() => [n, 'ok', 'متصل']).catch(() => [n, 'bad', 'فشل الاختبار'])));
      checks.push(['النموذج اللغوي', 'wait', s.llm_configured ? 'المفتاح مضبوط، لم يُختبر' : 'غير مستخدم (إجابات بالقواعد)']);
      info = { tools, checks };
      if (state === 'idle') set('ready', s.llm_configured ? '' : 'يجيب عن الأسئلة الشائعة من نتائج المحركات، دون نموذج لغوي.');
    } catch (e) {
      info = { tools: [], checks: [['خادم بَيِّنَة', 'bad', 'غير متصل']] };
      set('idle', 'الخادم غير متصل. العرض بصري فقط.');
    }
    all();
  }
  const llmResult = ok => { const c = info && info.checks.find(c => c[0] === 'النموذج اللغوي'); if (c) { c[1] = ok ? 'ok' : 'bad'; c[2] = ok ? 'متصل' : 'فشل آخر طلب'; } all(); };

  function mount(el) {
    el.classList.add('ag');
    el.innerHTML = `<div class="ag-face"><div class="ag-orbit" aria-hidden="true"></div>${window.BOT_SVG}
        <h2>BEENA Intelligence Agent</h2><p class="ag-state" role="status"></p><p class="ag-note"></p></div>
      <div class="ag-side"><h3>اتصال المحركات</h3><ul class="ag-conn"><li class="wait"><i></i><span>جارٍ الاختبار</span></li></ul>
        <h3>الأدوات المتاحة</h3><ul class="ag-tools"></ul><h3>سجل النشاط</h3><ul class="ag-log"></ul></div>`;
    stages.add(el); paint(el);
    new IntersectionObserver(([e], o) => { if (e.isIntersecting && !checking) checking = check(); }).observe(el);
  }
  return { mount, set, log, llmResult };
})();
