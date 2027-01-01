// الخريطة التفاعلية (توأم رقمي تمثيلي). تعرض فقط: البيانات تأتي من /map/state أو من الإعادة المسجلة.
(() => {
  const LV = { low: ['منخفض', '#4F9475'], medium: ['متوسط', '#C5A878'], high: ['عالٍ', '#D9773B'], critical: ['حرج', '#C9503A'] };
  const NS = 'http://www.w3.org/2000/svg';
  const el = (t, a = {}, p) => { const e = document.createElementNS(NS, t); for (const k in a) e.setAttribute(k, a[k]); if (p) p.appendChild(e); return e; };
  const num = v => v == null ? 'غير متاح' : Math.round(v).toLocaleString('en');
  const level = z => z.level;   // يحسبه الخادم، ولا حدود في الواجهة

  function shape(z) {
    const { x, y, w, h, id } = z, c = Math.min(w, h) * .22;
    if (id === 'V-MT') return ['ellipse', { cx: x + w / 2, cy: y + h / 2, rx: w / 2, ry: h / 2 }];
    if (id === 'V-SA') return ['rect', { x, y, width: w, height: h, rx: w / 2 }];
    if (/V-G/.test(id)) return ['path', { d: `M${x} ${y + h}V${y + h * .45}Q${x} ${y} ${x + w / 2} ${y}Q${x + w} ${y} ${x + w} ${y + h * .45}V${y + h}Z` }];
    return ['path', { d: `M${x + c} ${y}H${x + w - c}L${x + w} ${y + c}V${y + h - c}L${x + w - c} ${y + h}H${x + c}L${x} ${y + h - c}V${y + c}Z` }];
  }

  function create(root, opt = {}) {
    root.classList.add('twin');
    root.innerHTML = `<div class="tw-bar">
      <button type="button" data-a="play"></button>
      <label>السرعة <input type="range" min="0.25" max="3" step="0.25" value="1" aria-label="سرعة المحاكاة"></label>
      <button type="button" data-a="in" aria-label="تكبير">+</button><button type="button" data-a="out" aria-label="تصغير">−</button>
      <button type="button" data-a="reset">كل الخريطة</button><span class="tw-time"></span></div>
      <div class="tw-body"><div class="tw-stage"><svg role="group" aria-label="خريطة المناطق الافتراضية"></svg><div class="tw-tip" hidden></div></div>
      <aside class="tw-info" aria-live="polite"><p>اختاري منطقة لعرض تفاصيلها.</p></aside></div>
      <p class="tw-note">مخطط افتراضي، وليس خريطة حقيقية. النقاط حركة تمثيلية مبنية على بيانات محاكاة وليست تتبعاً لأشخاص. كل نقطة على الممرات ≈ 150 شخصاً.</p>
      <p class="tw-legend">${Object.values(LV).map(([n, c]) => `<span><i style="background:${c}"></i>${n}<small></small></span>`).join('')}<span><i class="odd"></i>حركة غير معتادة</span></p>`;
    const q = s => root.querySelector(s), svg = q('svg'), tip = q('.tw-tip'), info = q('.tw-info');
    let state, sel = null, full, view, dots = [], speed = 1, clock = 0, last = 0, seen = true;
    let playing = !matchMedia('(prefers-reduced-motion: reduce)').matches;

    const setView = v => { view = v; svg.setAttribute('viewBox', v.join(' ')); };
    const zoom = k => { const [x, y, w, h] = view, nw = Math.min(full[2], Math.max(full[2] / 4, w * k)), nh = nw * h / w;
      setView(nw >= full[2] ? [...full] : [x + (w - nw) / 2, y + (h - nh) / 2, nw, nh]); };
    const playLabel = () => q('[data-a=play]').textContent = playing ? 'إيقاف الحركة' : 'تشغيل الحركة';
    root.querySelector('.tw-bar').onclick = e => { const a = e.target.dataset.a; if (!a || !full) return;
      if (a === 'play') { playing = !playing; playLabel(); } else if (a === 'reset') setView([...full]); else zoom(a === 'in' ? .75 : 1.33); };
    q('input').oninput = e => speed = +e.target.value;
    svg.addEventListener('wheel', e => { if (!e.ctrlKey || !full) return; e.preventDefault(); zoom(e.deltaY < 0 ? .85 : 1.18); }, { passive: false });
    let drag = null;
    svg.onpointerdown = e => { if (view && view[2] < full[2]) drag = [e.clientX, e.clientY, ...view]; };
    addEventListener('pointerup', () => drag = null);
    svg.addEventListener('pointermove', e => { if (!drag) return; const k = drag[4] / svg.clientWidth;
      setView([drag[2] - (e.clientX - drag[0]) * k, drag[3] - (e.clientY - drag[1]) * k, drag[4], drag[5]]); });
    new IntersectionObserver(([e]) => seen = e.isIntersecting).observe(root);
    playLabel();

    function details() {
      const z = state && state.zones.find(z => z.id === sel); if (!z) return;
      const now = level(z), next = z.level_next;
      const flag = z.anomalous == null ? 'غير متاح' : z.anomalous ? 'حركة غير معتادة' + (z.anomaly_reason ? ': ' + z.anomaly_reason : '') : 'لا توجد حركة غير معتادة';
      const rows = [['مستوى الازدحام الآن', now ? LV[now][0] : 'غير متاح'],
        ['الإشغال (محاكى)', z.occupancy != null ? num(z.occupancy) + ' شخص' : Math.round(z.ratio * 100) + '٪ من السعة'],
        ['الطاقة الاستيعابية', num(z.capacity)], ...(z.density != null ? [['الكثافة (مساحة افتراضية)', z.density + ' شخص/م²']] : []), ['الداخلون خلال 30 دقيقة', num(z.inflow)], ['الخارجون خلال 30 دقيقة', num(z.outflow)],
        ['الموظفون المتاحون', num(z.staff_available)], ['الموظفون المطلوبون', num(z.staff_required)], ['المقترح بعد 30 دقيقة (يحسب التنقل)', num(z.staff_proposed)],
        ['التوقع بعد 30 دقيقة', !next ? 'غير متاح' : LV[next][0] + (z.expected != null ? `، نحو ${num(z.expected)}` : '') + (z.confidence != null ? ` (ثقة ${Math.round(z.confidence * 100)}٪)` : '')],
        ['الحالة', flag]];
      info.innerHTML = `<h3>${z.name}</h3><dl>${rows.map(([k, v]) => `<div><dt>${k}</dt><dd>${v}</dd></div>`).join('')}</dl>`;
    }

    function render(s) {
      state = s;
      const top = Math.max(...s.zones.map(z => z.y + z.h));
      const zs = s.zones.map(z => ({ ...z, y: top - z.y - z.h })), pos = Object.fromEntries(zs.map(z => [z.id, [z.x + z.w / 2, z.y + z.h / 2]]));
      if (!full) { const m = innerWidth < 700 ? 160 : 70; full = [-m, -40, Math.max(...zs.map(z => z.x + z.w)) + 2 * m, top + 100]; setView([...full]); }
      q('.tw-time').textContent = s.at ? 'محاكاة · ' + s.at.slice(0, 16).replace('T', ' ') : 'محاكاة';
      if (s.level_bounds) { const b = s.level_bounds.map(v => Math.round(v * 100));   // معنى كل مستوى بالأرقام
        [`حتى ${b[0]}٪`, `حتى ${b[1]}٪`, `حتى ${b[2]}٪`, `فوق ${b[2]}٪`].forEach((t, i) => root.querySelectorAll('.tw-legend small')[i].textContent = ` (${t})`); }
      svg.innerHTML = ''; dots = [];
      const paths = el('g', { class: 'tw-links' }, svg);
      s.links.forEach(([a, b]) => el('line', { x1: pos[a][0], y1: pos[a][1], x2: pos[b][0], y2: pos[b][1] }, paths));
      const layer = el('g', {}, svg), people = el('g', { class: 'tw-people' }, svg), labels = el('g', { class: 'tw-labels' }, svg);
      const dot = (r, fill, move) => { const c = el('circle', { r, fill }, people); dots.push([c, move]); };
      zs.forEach((z, i) => {
        const lv = (opt.colorNow ? level(z) : z.level_next) || level(z), [tag, attrs] = shape(z), [cx, cy] = pos[z.id];
        const g = el('g', { class: 'tw-zone' + (z.anomalous ? ' tw-odd' : '') + (z.id === sel ? ' on' : ''), tabindex: 0, role: 'button',
          'data-id': z.id, 'aria-label': `${z.name}، ${LV[lv][0]}`, style: `--c:${LV[lv][1]}` }, layer);
        el(tag, { ...attrs, class: 'body' }, g);
        el(tag, { ...attrs, class: 'inner', style: `transform-origin:${cx}px ${cy}px` }, g);
        const open = () => { sel = z.id; layer.querySelectorAll('.tw-zone').forEach(x => x.classList.toggle('on', x === g)); details(); opt.onSelect && opt.onSelect(z.id); };
        g.onclick = open;
        g.onkeydown = e => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); open(); } };
        const show = () => { tip.hidden = false; tip.innerHTML = `<b>${z.name}</b><span>${opt.colorNow ? 'الآن' : 'المتوقع'}: ${LV[lv][0]}</span><span>الإشغال: ${z.ratio != null ? Math.round(z.ratio * 100) + '٪' : 'غير متاح'}</span>`;
          const a = g.getBoundingClientRect(), b = svg.getBoundingClientRect();
          tip.style.left = Math.max(0, Math.min(b.width - 170, a.left - b.left + a.width / 2 - 85)) + 'px'; tip.style.top = Math.max(0, a.top - b.top - 84) + 'px'; };
        g.onpointerenter = g.onfocus = show; g.onpointerleave = g.onblur = () => tip.hidden = true;

        const gate = z.w < 150, t = el('text', { x: cx, y: gate ? z.y + z.h + 30 : z.id === 'V-MT' ? z.y + z.h - 30 : cy + 7, 'text-anchor': 'middle', direction: 'rtl' }, labels);
        t.textContent = z.name;

        const crowd = Math.round((z.occupancy ?? z.ratio * 4000) / (z.id === 'V-MT' ? 300 : 350));
        const n = Math.min(crowd, z.id === 'V-MT' ? 90 : gate ? 10 : 28);
        for (let k = 0; k < n; k++) {
          const f = (k * .618) % 1, f2 = (k * .414 + .13) % 1, col = k % 3 ? '#F5F4EF' : '#E6CF9F';
          if (z.id === 'V-MT') { const rad = .34 + .48 * f;   // طواف عكس عقارب الساعة
            dot(3, col, t => { const a = -(f2 * 6.283 + t * (.55 - .25 * f)); return [cx + Math.cos(a) * z.w / 2 * rad, cy + Math.sin(a) * z.h / 2 * rad, .9]; }); }
          else if (z.id === 'V-SA') dot(3, col, t => { const p = (f2 + t * .07) % 1, down = k % 2;   // السعي ذهاباً وإياباً
            return [cx + (down ? 1 : -1) * z.w * (.12 + .18 * f), z.y + 20 + (z.h - 40) * (down ? p : 1 - p), .9]; });
          else dot(2.5, col, t => [z.x + z.w * (.14 + .72 * f), z.y + z.h * (.2 + .6 * f2), .35 + .45 * Math.abs(Math.sin(t * .8 + k))]);
        }
      });
      const m = pos['V-MT'];
      if (m) { el('rect', { x: m[0] - 26, y: m[1] - 26, width: 52, height: 52, rx: 4, class: 'kaaba' }, labels);
        el('rect', { x: m[0] - 26, y: m[1] - 14, width: 52, height: 8, fill: '#C5A878' }, labels); }
      (s.movements || []).forEach(([a, b, persons]) => {
        const n = Math.min(Math.round(persons / 150), 40), A = pos[a], B = pos[b];
        for (let k = 0; k < n; k++) dot(3.5, '#F3DFAE', t => { const p = (k / n + t * .12) % 1;
          return [A[0] + (B[0] - A[0]) * p, A[1] + (B[1] - A[1]) * p, Math.min(1, 5 * p, 5 * (1 - p))]; });
      });
      details(); paint();
    }

    const paint = () => dots.forEach(([c, f]) => { const [x, y, o] = f(clock); c.setAttribute('cx', x); c.setAttribute('cy', y); c.setAttribute('opacity', o); });
    function frame(now) { const dt = Math.min(.05, (now - last) / 1000 || 0); last = now;
      if (playing && seen && !document.hidden) { clock += dt * speed; paint(); } requestAnimationFrame(frame); }
    requestAnimationFrame(frame);

    const cache = new Map(); let ticket = 0;
    async function load(at, fallback) {
      const mine = ++ticket; root.classList.add('loading');
      try {
        if (!cache.has(at)) { const r = await fetch('/map/state?at=' + encodeURIComponent(at)); if (!r.ok) throw new Error(); cache.set(at, await r.json()); }
        if (mine === ticket) { render(cache.get(at)); root.classList.remove('offline'); }
        return cache.get(at);
      } catch (e) {
        if (mine !== ticket) return;
        if (fallback) render(fallback); else if (!state) info.innerHTML = '<p class="err">تعذر تحميل الخريطة. شغّلي الخادم بملف start.bat ثم حدّثي الصفحة.</p>';
        root.classList.add('offline');
      } finally { if (mine === ticket) root.classList.remove('loading'); }
    }
    const select = id => { sel = id; svg.querySelectorAll('.tw-zone').forEach(g => g.classList.toggle('on', g.dataset.id === id)); details(); };
    return { load, render, select, get selected() { return sel; } };
  }
  window.Twin = { create, levels: LV };
})();
