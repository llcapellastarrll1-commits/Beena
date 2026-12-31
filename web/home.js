// أقسام الرئيسية الجديدة. كل رقم هنا يُقرأ من المحركات، ولا قيم ثابتة.
(() => {
  const anchor = document.getElementById('srv'); if (!anchor) return;
  const box = document.createElement('div');
  box.innerHTML = `<div class="flow"><h2>المؤشرات التشغيلية (محاكاة)</h2><div class="ops" id="ops"><p>جارٍ قراءة المحركات…</p></div></div>
    <div class="flow"><h2>خريطة الازدحام المتوقع</h2><div id="home-twin"></div></div>
    <div class="flow"><h2>المحرك الذكي والوكيل</h2><div data-agent class="compact"></div>
      <p class="links"><a class="btn" href="engine.html">فتح المحرك الذكي</a><a class="btn alt" href="live.html">فتح صفحة الوكيل</a></p></div>
    <div class="flow"><h2>ماذا تقدم المنصة</h2><ul class="caps">
      <li><a href="live.html">توقع الازدحام بعد 30 دقيقة لكل منطقة</a></li><li><a href="engine.html">كشف الحركة غير المعتادة (تجريبي)</a></li>
      <li><a href="engine.html">اقتراح توزيع الموظفين</a></li><li><a href="#forecast">توقع الطلب وتنزيل تقرير CSV</a></li></ul></div>
    <h2>التنبؤ والموارد والتقارير</h2>`;
  anchor.before(box);
  const twin = Twin.create(document.getElementById('home-twin'));
  const out = document.getElementById('ops'), fail = () => {
    twin.render(Monitor.frame(2, 44));
    out.innerHTML = '<p>الخادم غير متصل. الخريطة أدناه تعرض محاكاة تجريبية مضمنة، والمؤشرات تظهر عند الاتصال.</p>'; };
  fetch('/status').then(r => r.json()).then(async s => {
    const m = await twin.load(s.now); if (!m) return fail();
    const sum = f => m.zones.reduce((a, z) => a + f(z), 0), card = (t, v) => `<div><small>${t}</small><b>${v}</b></div>`;
    out.innerHTML = card('الإشغال الكلي', Math.round(sum(z => z.occupancy)).toLocaleString('en')) +
      card('مناطق عالية أو حرجة بعد 30 دقيقة', sum(z => +['high', 'critical'].includes(z.level_next)) + ' من ' + m.zones.length) +
      card('مناطق حركتها غير معتادة', sum(z => +z.anomalous)) + card('عجز الموظفين بعد إعادة التوزيع', Math.round(m.optimized_deficit) + ` <s>${m.static_deficit}</s>`) +
      `<p>قيم محاكاة عند ${m.at.slice(0, 16)}، وليست بيانات حية. المشطوب هو العجز قبل إعادة التوزيع.</p>`;
  }).catch(fail);
})();
