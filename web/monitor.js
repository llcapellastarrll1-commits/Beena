// مركز المراقبة التشغيلية. ترتيب المصادر: الخادم، ثم آخر بيانات مخزنة، ثم المحاكاة المضمنة (D.mon). كلها محاكاة.
(() => {
  const M = D.mon, ORDER = ['low', 'medium', 'high', 'critical'];
  const NM = { 'V-GN': 'البوابة الشمالية', 'V-GS': 'البوابة الجنوبية', 'V-GE': 'البوابة الشرقية', 'V-CN': 'الممر الشمالي', 'V-CS': 'الممر الجنوبي',
    'V-MT': 'المطاف', 'V-PR': 'المصلى', 'V-SA': 'المسعى', 'V-EW': 'المخرج الشمالي', 'V-ES': 'المخرج الجنوبي' };
  const hm = k => `${String(k >> 1).padStart(2, '0')}:${k % 2 ? '30' : '00'}`;
  const LV = () => Twin.levels, n = v => Math.round(v).toLocaleString('en');

  function frame(day, k) {
    const d = M.days[day], f = d.f[k];
    const zones = M.zones.map((z, i) => { const r = f[i], has = r.length > 3; return {
      id: z[0], name: NM[z[0]], x: z[1], y: z[2], w: z[3], h: z[4], occupancy: r[0], capacity: r[1], ratio: r[0] / r[1], level: ORDER[r[2]],
      level_next: has ? ORDER[r[3]] : null, confidence: null, expected: null, anomalous: null, inflow: null, outflow: null,
      staff_proposed: has ? r[4] : null, staff_available: has ? r[5] : null, staff_required: null }; });
    const occ = Object.fromEntries(zones.map(z => [z.id, z.occupancy]));
    // حركة تمثيلية على المسارات، متناسبة مع إشغال المنطقة المصدر
    return { at: `${d.date}T${hm(k)}`, zones, links: M.links, movements: M.links.map(([a, b]) => [a, b, Math.round(occ[a] * .25)]) };
  }
  window.Monitor = { frame };

  const root = document.getElementById('monitor');
  root.innerHTML = `<div class="cc-head"><h2>مركز المراقبة التشغيلية</h2><p class="cc-link" role="status"><i></i><span></span><button type="button" hidden>إعادة المحاولة</button></p></div>
    <div class="cc-kpi" id="cc-kpi"></div>
    <div class="cc-time"><select id="md" aria-label="اليوم"></select><button type="button" id="mp"></button><input id="mt" type="range" min="0" max="47" aria-label="الوقت"><b id="mc" dir="ltr"></b></div>
    <div id="cc-twin"></div>
    <div class="cc-row"><div><h3>التنبيهات والتوصيات</h3><ul class="cc-alerts" id="al" aria-live="polite"></ul></div><div><h3>وكيل بَيِّنَة</h3><div data-agent></div></div></div>
    <div class="cc-row even"><div><h3>الإشغال الكلي خلال اليوم</h3><div id="cc-day"></div></div><div><h3>حمل المناطق الآن</h3><div id="cc-load"></div></div></div>`;
  const $ = s => root.querySelector(s), twin = Twin.create($('#cc-twin'), { colorNow: true });
  $('#md').innerHTML = M.days.map((d, i) => `<option value="${i}">${d.name} (${d.date})</option>`).join('');
  $('#md').value = 2; $('#mt').value = 44;
  let play = false, pending = false, online = null, ticket = 0, state;

  function link(mode, text) { const e = $('.cc-link'); e.dataset.mode = mode; e.querySelector('span').textContent = text; e.querySelector('button').hidden = mode === 'live' || mode === 'wait'; }
  const key = at => 'beena-map-v2:' + at;
  const cached = at => { try { return JSON.parse(localStorage.getItem(key(at))); } catch (e) { return null; } };

  function paint(s) {
    state = s; twin.render(s);
    if (!twin.selected) twin.select([...s.zones].sort((a, b) => b.ratio - a.ratio)[0].id);
    const now = z => z.level, hot = l => l === 'high' || l === 'critical';
    const has = s.zones.every(z => z.level_next), staff = s.zones.every(z => z.staff_available != null && z.staff_proposed != null);
    const need = s.static_deficit != null ? Math.round(s.optimized_deficit) : null;
    const kpi = [['الإشغال الكلي', n(s.zones.reduce((a, z) => a + z.occupancy, 0))],
      ['مناطق عالية أو حرجة الآن', s.zones.filter(z => hot(now(z))).length],
      ['متوقعة بعد 30 دقيقة', has ? s.zones.filter(z => hot(z.level_next)).length : 'غير متاح'],
      need != null ? ['عجز الموظفين بعد التوزيع', need] : ['الموظفون المقترحون', staff ? n(s.zones.reduce((a, z) => a + z.staff_proposed, 0)) : 'غير متاح']];
    $('#cc-kpi').innerHTML = kpi.map(([t, v]) => `<div><small>${t}</small><b>${v}</b></div>`).join('');
    const bad = s.zones.filter(z => hot(now(z)) || hot(z.level_next) || z.anomalous).sort((a, b) => b.ratio - a.ratio);
    $('#al').innerHTML = bad.length ? bad.map(z => `<li><button type="button" data-id="${z.id}" style="--c:${LV()[now(z)][1]}"><b>${z.name}</b><span>الآن ${LV()[now(z)][0]}${z.level_next ? `، المتوقع ${LV()[z.level_next][0]}` : ''}</span>${z.staff_proposed != null ? `<em>الموظفون المقترحون ${z.staff_proposed} (المتاحون ${z.staff_available})</em>` : ''}${z.anomalous ? `<em>حركة غير معتادة: ${z.anomaly_reason || 'سبب غير محدد'}</em>` : ''}</button><p class="ack" data-ack="${z.id}"></p></li>`).join('') : '<li class="calm">لا توجد تنبيهات في هذا الوقت.</li>';
    $('#cc-load').innerHTML = [...s.zones].sort((a, b) => b.ratio - a.ratio).map(z => `<div class="cc-bar"><span>${z.name}</span><i><u style="width:${Math.min(100, z.ratio / 1.4 * 100)}%;background:${LV()[now(z)][1]}"></u></i><b>${Math.round(z.ratio * 100)}٪</b></div>`).join('');
    const tot = M.days[$('#md').value].f.map(f => f.reduce((a, r) => a + r[0], 0)), max = Math.max(...tot) * 1.1, k = +$('#mt').value;
    const pt = (v, i) => `${i * 600 / 47},${170 - v / max * 160}`;
    $('#cc-day').innerHTML = `<svg viewBox="0 0 600 190" role="img" aria-label="الإشغال الكلي خلال اليوم"><path d="M0 170L${tot.map(pt).join('L')}L600 170Z" fill="#4F947533"/><polyline points="${tot.map(pt).join(' ')}" fill="none" stroke="#263C32" stroke-width="2.5"/><line x1="${k * 600 / 47}" x2="${k * 600 / 47}" y1="0" y2="170" stroke="#C5A878" stroke-width="2"/><circle cx="${k * 600 / 47}" cy="${170 - tot[k] / max * 160}" r="5" fill="#C5A878"/><text x="0" y="187">00:00</text><text x="600" y="187" text-anchor="end">23:30</text></svg><small>من المحاكاة المسجلة لليوم المختار. أعلى قيمة ${n(Math.max(...tot))}.</small>`;
  }

  // استلام التنبيهات: يسجل من استلم ومتى. متاح عند الاتصال ولدور المشغل فأعلى
  const ACT = { seen: 'استلمت', dispatched: 'أرسلت فريقاً', dismissed: 'إنذار غير صحيح' };
  const DONE = { seen: 'تم الاستلام', dispatched: 'أُرسل فريق', dismissed: 'إنذار غير صحيح' };
  async function acks(rows) {
    const me = await window.ME, slot = state.at.slice(0, 16).replace(' ', 'T');
    if (!me || online !== true) return;
    try { rows ||= await (await fetch('/alerts/acks?at=' + slot)).json(); } catch (e) { return; }
    root.querySelectorAll('[data-ack]').forEach(p => {
      const last = rows.filter(r => r.zone_id === p.dataset.ack).pop(); p.textContent = '';
      if (last) p.append(`${DONE[last.action]} · ${last.user === 'local' ? 'هذا الجهاز' : last.user} · ${new Date(last.at * 1000).toLocaleTimeString('en-GB').slice(0, 5)} `);
      if (me.role === 'viewer') return;
      Object.entries(ACT).forEach(([k, t]) => { if (last && last.action === k) return;
        const b = document.createElement('button'); b.type = 'button'; b.textContent = t;
        b.onclick = async () => { b.disabled = true;
          const r = await fetch('/alerts/ack', { method: 'POST', headers: { 'content-type': 'application/json' }, body: JSON.stringify({ at: slot, zone_id: p.dataset.ack, action: k }) });
          if (r.ok) acks(await r.json()); else b.textContent = 'تعذر الحفظ'; };
        p.append(b); });
    });
  }

  async function show() {
    const day = +$('#md').value, k = +$('#mt').value, base = frame(day, k), mine = ++ticket;
    $('#mc').textContent = hm(k); $('#mp').textContent = play ? 'إيقاف التشغيل' : 'تشغيل اليوم';
    const offline = () => { const c = cached(base.at);
      if (c) { paint(c.data); link('cache', `الخادم غير متصل. بيانات محاكاة مخزنة من ${c.saved}`); }
      else { paint(base); link('sim', 'الخادم غير متصل. نموذج محاكاة تجريبي مضمن'); } };
    if (!online) offline();
    if (online === false) return;
    if (online === null) link('wait', 'جارٍ التحقق من الخادم. المعروض محاكاة مضمنة');
    pending = true;
    try {
      const r = await fetch('/map/state?at=' + base.at, { signal: AbortSignal.timeout(8000) });
      if (!r.ok) throw new Error(r.status);
      const data = await r.json(); if (mine !== ticket) return;
      online = true; paint(data); acks(); link('live', 'متصل بالخادم. مخرجات المحركات على بيانات محاكاة');
      try { localStorage.setItem(key(base.at), JSON.stringify({ saved: new Date().toLocaleString('en-GB'), data })); } catch (e) {}
    } catch (e) { if (mine !== ticket) return; online = false; offline(); }
    finally { if (mine === ticket) pending = false; }
  }
  $('.cc-link button').onclick = () => { online = null; show(); };
  $('#al').onclick = e => { const b = e.target.closest('button[data-id]'); if (b) { twin.select(b.dataset.id); $('#cc-twin').scrollIntoView({ behavior: 'smooth' }); } };
  $('#md').onchange = $('#mt').oninput = show;
  $('#mp').onclick = () => { play = !play; show(); };
  let started = false;
  const start = () => { if (!started && location.hash === '#monitor') { started = true; show(); } };
  addEventListener('hashchange', start); start();
  setInterval(() => { if (started && play && !pending && location.hash === '#monitor' && !document.hidden) { $('#mt').value = (+$('#mt').value + 1) % 48; show(); } }, 3000);
})();
