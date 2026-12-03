const form = document.getElementById('form');
const out = document.getElementById('result');
const btn = form.querySelector('.go');

const SAMPLES = {
  low:  {person_age:34, person_income:72000, person_home_ownership:'MORTGAGE', person_emp_length:8, loan_amnt:9000, loan_int_rate:8.9, loan_intent:'PERSONAL', loan_grade:'B', cb_person_cred_hist_length:10, cb_person_default_on_file:'N'},
  high: {person_age:22, person_income:20000, person_home_ownership:'RENT', person_emp_length:0, loan_amnt:15000, loan_int_rate:18.5, loan_intent:'MEDICAL', loan_grade:'F', cb_person_cred_hist_length:2, cb_person_default_on_file:'Y'}
};
const NAMES = {person_age:'Age', person_income:'Income', person_emp_length:'Years employed', loan_amnt:'Loan amount', loan_int_rate:'Interest rate', loan_percent_income:'Loan vs. income', cb_person_cred_hist_length:'Credit history length'};
const CATS = {person_home_ownership:'Home', loan_intent:'Purpose', loan_grade:'Grade', cb_person_default_on_file:'Past default'};

function pretty(f) {
  if (NAMES[f]) return NAMES[f];
  for (const c in CATS) if (f.startsWith(c + '_')) {
    const v = f.slice(c.length + 1);
    return `${CATS[c]}: ${v[0] + v.slice(1).toLowerCase()}`;
  }
  return f;
}
function calcShare() {
  const inc = +form.person_income.value, amt = +form.loan_amnt.value;
  form.loan_percent_income.value = inc > 0 && amt > 0 ? Math.min(amt / inc, 1).toFixed(2) : '';
}
function fill(o) { Object.entries(o).forEach(([k, v]) => form.elements[k].value = v); calcShare(); }

form.addEventListener('input', calcShare);
document.querySelectorAll('[data-sample]').forEach(b =>
  b.addEventListener('click', () => { fill(SAMPLES[b.dataset.sample]); form.requestSubmit(); }));

async function post(url, body) {
  const r = await fetch(url, {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify(body)});
  if (!r.ok) {
    const d = (await r.json().catch(() => ({}))).detail;
    throw new Error(typeof d === 'string' ? d : d?.[0]?.msg || 'The server could not process this request.');
  }
  return r.json();
}

form.addEventListener('submit', async e => {
  e.preventDefault();
  const body = {};
  for (const el of form.elements) if (el.name) body[el.name] = el.type === 'number' || el.name === 'loan_percent_income' ? Number(el.value) : el.value;
  btn.classList.add('busy');
  try {
    const [p, x] = await Promise.all([post('/predict', body), post('/explain?top_n=6', body)]);
    render(p, x);
  } catch (err) {
    out.innerHTML = `<div class="err"><b>Assessment failed</b><br>${err.message}<br>Check the values and try again.</div>`;
  } finally { btn.classList.remove('busy'); }
});

function render(p, x) {
  const high = p.default_prediction === 1;
  const pct = p.default_probability * 100, th = p.threshold;
  const max = Math.max(...x.top_factors.map(f => Math.abs(f.shap_value)), 1e-6);
  const ang = Math.PI * (1 - th), tx = 110 + 90 * Math.cos(ang), ty = 110 - 90 * Math.sin(ang);
  const tx2 = 110 + 102 * Math.cos(ang), ty2 = 110 - 102 * Math.sin(ang);
  out.style.setProperty('--c', high ? 'var(--bad)' : 'var(--ok)');
  out.innerHTML = `
    <div class="gauge">
      <svg viewBox="0 0 220 125"><path class="track" d="M20 110 A90 90 0 0 1 200 110"/>
        <path class="arc" id="arc" d="M20 110 A90 90 0 0 1 200 110"/>
        <line class="tick" id="tick" x1="${tx.toFixed(1)}" y1="${ty.toFixed(1)}" x2="${tx2.toFixed(1)}" y2="${ty2.toFixed(1)}"/></svg>
      <div class="gv"><b id="num">0.0%</b><small>chance of default</small></div>
    </div>
    <p class="verdict">${high ? 'High risk' : 'Low risk'}</p>
    <p class="note">Flagged as high risk above ${(th * 100).toFixed(0)}% (the dark tick on the dial)</p>
    <h3>What drove this result</h3>
    <p class="sub">Red bars raise the risk, green bars lower it.</p>
    <ul class="factors">${x.top_factors.map(f => {
      const up = f.shap_value > 0;
      return `<li><span>${pretty(f.feature)}</span><div class="bar"><i class="${up ? 'up' : 'down'}" data-w="${(Math.abs(f.shap_value) / max * 50).toFixed(1)}"></i></div></li>`;
    }).join('')}</ul>`;
  requestAnimationFrame(() => requestAnimationFrame(() => {
    document.getElementById('arc').style.strokeDashoffset = 282.74 * (1 - Math.min(p.default_probability, 1));
    document.getElementById('tick').style.opacity = 1;
    out.querySelectorAll('.bar i').forEach((b, i) => setTimeout(() => b.style.width = b.dataset.w + '%', 350 + i * 90));
    countUp(document.getElementById('num'), pct);
  }));
}

function countUp(el, to) {
  const t0 = performance.now(), dur = 1300;
  (function step(t) {
    const k = Math.min((t - t0) / dur, 1), e = 1 - Math.pow(1 - k, 3);
    el.textContent = (to * e).toFixed(1) + '%';
    if (k < 1) requestAnimationFrame(step);
  })(t0);
}
