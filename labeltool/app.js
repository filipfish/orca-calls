// Call Labeler: name, split, merge and reject clusters of Southern Resident calls.
const TYPES = ['S1','S2i','S2ii','S2iii','S3','S4','S5','S6','S7','S8','S10','S12','S13','S14','S16','S17','S18','S19',
  'S22','S31','S33','S36','S37','S40','S41','S42','S44','whistle','buzz/click','noise','mixed'];
document.getElementById('types').innerHTML = TYPES.map(t => `<option value="${t}">`).join('');
let state = null, cur = null, sel = new Set();
const audio = new Audio();
const $ = id => document.getElementById(id);

async function api(op, body) {
  const r = await fetch(op ? `/api/${op}` : '/api/state', op ? { method: 'POST', body: JSON.stringify(body) } : {});
  if (!r.ok) { alert(await r.text()); return; }
  state = await r.json(); sel.clear();
  if (!state.clusters.find(c => c.id === cur)) cur = state.clusters[0]?.id;
  render();
}

function render() {
  $('stats').innerHTML = `view <b>${state.view}</b> · <b>${state.clusters.length}</b> clusters · ` +
    `<b>${state.named_clips}</b> clips named · <b>${state.rejected}</b> rejected`;
  $('list').innerHTML = state.clusters.map(c =>
    `<button class="${c.id === cur ? 'on' : ''}" data-id="${c.id}"><span>${c.review ? 'Review' : '#' + c.id} <span class="nm">${c.name || ''}</span></span><span>${c.size}</span></button>`).join('');
  const c = state.clusters.find(c => c.id === cur);
  if (!c) { $('main').innerHTML = '<div class="empty">No clusters.</div>'; return; }
  const others = state.clusters.filter(o => o.id !== c.id).map(o => `<option value="${o.id}">#${o.id} ${o.name || ''} (${o.size})</option>`).join('');
  $('main').innerHTML = `
    <div class="bar"><h2>${c.review ? 'Review queue' : `Cluster #${c.id}`}</h2>
      <input id="name" list="types" placeholder="Call type, e.g. S1" value="${c.name || ''}" style="width:180px">
      <button class="btn pri" id="save">${c.review ? 'Label selected' : 'Name whole cluster'}</button>
      ${c.review ? '' : '<button class="btn pri" id="labelsel">Label selected calls only</button>'}
      <span class="sites">${c.size} calls · ${Object.entries(c.sites).map(([k, v]) => `${k} ${v}`).join(' · ')}</span></div>
    ${c.catalog && c.catalog.length ? `<div class="bar cat"><span class="sites">Sounds most like (a hint: on clean catalogue calls the top guess is right about 6 times in 10):</span>${c.catalog.map(m =>
      `<button class="btn chip" data-cat="${m.file}" data-type="${m.type}">▶ ${m.type} <span class="sites">${m.pods ? m.pods.replace(/ /g, '') + ' pod' : ''}</span></button>`).join('')}
      <button class="btn" id="drawer">Show reference catalogue</button></div>` : ''}
    <div id="catalog" class="catgrid" hidden><p class="hint" style="grid-column:1/-1">REFERENCE CATALOGUE: example recordings of each known call type from the SFU library. These are NOT calls from this cluster. Compare them with the montage and tiles below.</p>${state.catalog.map(m =>
      `<figure data-cat="${m.file}" data-type="${m.type}"><img src="/${m.spectrogram}" alt="Catalogue spectrogram of ${m.type}" loading="lazy"><figcaption>▶ ${m.type} <span class="sites">${(m.pods || '').replace(/ /g, '')} pod</span></figcaption></figure>`).join('')}</div>
    ${c.montage ? `<img class="montage" src="/${c.montage}" alt="Spectrograms of the strongest members of cluster ${c.id}">`
      : '<div class="hint">Review queue: calls the classifier is least sure about. Select tiles, type their call type, press Label selected.</div>'}
    <div class="bar">
      ${c.review ? '' : '<button class="btn" id="split">Split selected into new cluster</button>'}
      <button class="btn" id="reject">Reject selected</button>
      <select id="other"><option value="">Merge another cluster into this…</option>${others}</select>
      <span class="sites" id="selcount">0 selected</span></div>
    <div class="hint">Click a tile to select it, ▶ to listen. Showing the ${c.members.length} strongest members.
      Mixed cluster? Select the calls of one type, type the name, press <b>Label selected calls only</b>. Repeat per type. Only use <b>Name whole cluster</b> when nearly every call is the same type: it labels all ${c.size} calls, including ones not shown.</div>
    <div class="grid">${c.members.map(m =>
      `<div class="tile" data-id="${m.id}" data-a="${m.a}" data-b="${m.b}"><button class="play" aria-label="Play">▶</button><span>${m.label ? `<b class="lab">${m.label}</b><br>` : ''}${m.site}<br>${m.utc}</span></div>`).join('')}</div>`;
  if ($('drawer')) $('drawer').onclick = () => { $('catalog').hidden = !$('catalog').hidden; };
  if (location.hash === '#catalog' && $('catalog')) $('catalog').hidden = false;
  $('save').onclick = () => {
    const n = $('name').value.trim(); if (!n) return;
    if (c.review) { if (sel.size) api('review', { ids: [...sel], label: n }); }
    else api('name', { cluster: c.id, name: n });
  };
  if ($('labelsel')) $('labelsel').onclick = () => {
    const n = $('name').value.trim(); if (!n || !sel.size) return alert('Select some calls and type a name first');
    api('review', { ids: [...sel], label: n });
  };
  $('name').onkeydown = e => { if (e.key === 'Enter') $('save').click(); };
  if ($('split')) $('split').onclick = () => sel.size && api('split', { cluster: c.id, ids: [...sel] });
  $('reject').onclick = () => sel.size && api('reject', { ids: [...sel] });
  $('other').onchange = e => e.target.value && confirm(`Merge #${e.target.value} into #${c.id}?`) && api('merge', { into: c.id, other: e.target.value });
}

document.addEventListener('click', e => {
  const cat = e.target.closest('[data-cat]');
  if (cat) {
    audio.src = `/catalog/${cat.dataset.cat}.mp3`; audio.currentTime = 0; audio.play();
    if ($('name') && !$('name').value) $('name').value = cat.dataset.type;
    return;
  }
  const b = e.target.closest('aside button');
  if (b) { cur = b.dataset.id; sel.clear(); render(); $('main').scrollTop = 0; return; }
  const t = e.target.closest('.tile'); if (!t) return;
  if (e.target.closest('.play')) {
    document.querySelectorAll('.tile.playing').forEach(x => x.classList.remove('playing'));
    audio.src = `/clips/${t.dataset.id}.wav`; audio.currentTime = 0; audio.play(); t.classList.add('playing');
    audio.onended = () => t.classList.remove('playing');
    return;
  }
  t.classList.toggle('sel'); t.classList.contains('sel') ? sel.add(t.dataset.id) : sel.delete(t.dataset.id);
  $('selcount').textContent = `${sel.size} selected`;
});
document.addEventListener('keydown', e => {
  if (e.target.tagName === 'INPUT' || !state) return;
  const i = state.clusters.findIndex(c => c.id === cur);
  if (e.key === 'ArrowDown' || e.key === 'j') { cur = state.clusters[Math.min(i + 1, state.clusters.length - 1)].id; sel.clear(); render(); }
  if (e.key === 'ArrowUp' || e.key === 'k') { cur = state.clusters[Math.max(i - 1, 0)].id; sel.clear(); render(); }
});
api();
