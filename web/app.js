// Interfaz del buscador: tres vistas (buscar, comparar, métricas) sobre la API.

const NOMBRES = {
  ingenuo: 'Ingenuo',
  tfidf_ramos: 'TF-IDF de Ramos',
  tfidf_coseno: 'TF-IDF + coseno',
  bm25: 'BM25',
};
const FORMULAS = {
  ingenuo: 'Σ f(w,d)',
  tfidf_ramos: 'Σ f × log(|D| / f(w,D))',
  tfidf_coseno: 'coseno(q, d)',
  bm25: 'k1 = 1.5, b = 0.75',
};
let INFO = null;

// Clip de papel dibujado en SVG que sujeta cada hoja por el borde superior
const CLIP = `<svg class="clip" viewBox="0 0 22 58" aria-hidden="true"><path d="M11 44V15a3 3 0 0 1 6 0v32a6 6 0 0 1-12 0V8a4.5 4.5 0 0 1 9 0v6" fill="none" stroke="var(--clip)" stroke-width="2.2" stroke-linecap="round"/></svg>`;

const $ = (sel) => document.querySelector(sel);


function escapar(texto) {
  return String(texto).replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
}

function numero(v) {
  if (v >= 100) return v.toFixed(1);
  if (v >= 1) return v.toFixed(2);
  return v.toFixed(4);
}

async function pedir(url) {
  const r = await fetch(url);
  if (!r.ok) throw new Error((await r.json().catch(() => ({}))).detail || r.statusText);
  return r.json();
}

// ---------------------------------------------------------------------------
// Navegación entre vistas con el hash de la URL
// ---------------------------------------------------------------------------
function mostrarVista() {
  const vista = (location.hash || '#buscar').slice(1);
  document.querySelectorAll('.vista').forEach((s) => { s.hidden = s.id !== `vista-${vista}`; });
  document.querySelectorAll('.pestanas a').forEach((a) => {
    if (a.dataset.vista === vista) a.setAttribute('aria-current', 'page');
    else a.removeAttribute('aria-current');
  });
  if (vista === 'metricas') cargarMetricas();
}

// ---------------------------------------------------------------------------
// Fragmento con las palabras de la consulta resaltadas
// ---------------------------------------------------------------------------
function resaltar(fragmento) {
  let html = escapar(fragmento.texto);
  const palabras = (fragmento.resaltar || []).map((p) => p.replace(/[.*+?^${}()|[\]\\]/g, '\\$&'));
  if (palabras.length) {
    const re = new RegExp(`(^|[^\\w'])(${palabras.join('|')})(?=$|[^\\w'])`, 'g');
    html = html.replace(re, '$1<mark>$2</mark>');
  }
  return (fragmento.corte_inicio ? '…' : '') + html + (fragmento.corte_fin ? '…' : '');
}

function filaResultado(r, metodo, corpus) {
  const max = Math.max(...r.terminos_clave.map((t) => t.peso), 1e-9);
  const terminos = r.terminos_clave.map((t) => `
    <div class="termino">
      <span>${escapar(t.termino)}</span>
      <div class="pista"><div style="width:${(t.peso / max) * 100}%;background:var(--${metodo})"></div></div>
      <span>${numero(t.peso)}</span>
    </div>`).join('');
  const cats = corpus === 'reuters' && r.categorias.length
    ? `<span>categoría Reuters: ${escapar(r.categorias.join(', '))}</span>` : '';
  return `
    <article class="resultado">
      ${CLIP}
      <div class="pestana-doc"><b>puesto ${r.puesto}</b>${escapar(r.doc_id)}</div>
      ${r.frase_exacta ? '<span class="sello" title="El documento contiene la consulta completa; su puntaje sube un 10 %">frase exacta</span>' : ''}
      <div class="cuerpo">
        <h2>${escapar(r.titulo || '(sin título)')}</h2>
        ${cats ? `<div class="meta">${cats}</div>` : ''}
        <p class="fragmento">${resaltar(r.fragmento)}</p>
      </div>
      <div class="pesos">
        <div class="total">puntaje <strong>${numero(r.puntaje)}</strong></div>
        ${terminos}
      </div>
    </article>`;
}

// ---------------------------------------------------------------------------
// Vista Buscar
// ---------------------------------------------------------------------------
async function buscar(ev) {
  if (ev) ev.preventDefault();
  const q = $('#q').value.trim();
  const corpus = $('#corpus').value;
  const metodo = $('#metodo').value;
  const k = $('#k').value;
  const boton = $('#form-buscar .boton');
  boton.disabled = true;
  try {
    const datos = await pedir(`/api/buscar?q=${encodeURIComponent(q)}&k=${k}&metodo=${metodo}&corpus=${corpus}`);
    const total = INFO ? INFO.salud.corpus[corpus].documentos.toLocaleString('es-PE').replace(/[.,]/g, ' ') : '';
    const resumen = $('#resumen-buscar');
    resumen.hidden = false;
    resumen.innerHTML = datos.resultados.length
      ? `<span>${datos.resultados.length} documentos de ${total}, ordenados por ${NOMBRES[metodo]}</span>
         <span class="apagado">${datos.tiempo_ms} ms</span>`
      : '<span>Sin resultados</span>';
    $('#lista-buscar').innerHTML = datos.resultados.length
      ? datos.resultados.map((r) => filaResultado(r, metodo, corpus)).join('')
      : `<p class="vacio">${q ? 'Ninguna palabra de la consulta aparece en el corpus. Recuerda escribirla en inglés.' : 'Escribe una consulta para empezar.'}</p>`;
  } catch (e) {
    $('#lista-buscar').innerHTML = `<p class="vacio">No se pudo buscar: ${escapar(e.message)}</p>`;
  } finally {
    boton.disabled = false;
  }
}

// ---------------------------------------------------------------------------
// Vista Comparar: misma consulta con dos métodos, lado a lado
// ---------------------------------------------------------------------------
function columna(datos, otros, corpus) {
  const filas = datos.resultados.map((r) => {
    const enOtra = otros.indexOf(r.doc_id);
    const terms = r.terminos_clave.slice(0, 4).map((t) => `${t.termino} ${numero(t.peso)}`).join(', ');
    const cat = corpus === 'reuters' ? `<span class="cat">${escapar(r.categorias.join(', ') || 'sin categoría')}</span>` : '';
    return `
      <div class="fila-comp">
        <span class="puesto">${r.puesto}</span>
        <div style="display:flex;flex-direction:column;gap:4px;min-width:0">
          <span class="titulo">${escapar(r.titulo || '(sin título)')}</span>
          ${cat}
          <span class="terms">${escapar(terms)}</span>
          ${enOtra >= 0 ? `<span class="ambos">también en la otra lista, puesto ${enOtra + 1}</span>` : ''}
        </div>
        <span class="num">${numero(r.puntaje)}</span>
      </div>`;
  }).join('');
  return `
    <div class="carpeta">
      <div class="col-titulo" style="background:var(--${datos.metodo})">
        <h2>${NOMBRES[datos.metodo]}</h2><span>${escapar(FORMULAS[datos.metodo])}</span>
      </div>
      ${filas || '<p class="vacio">Sin resultados.</p>'}
    </div>`;
}

async function comparar(ev) {
  if (ev) ev.preventDefault();
  const q = $('#q2').value.trim();
  const corpus = $('#corpus2').value;
  const a = $('#metodo-a').value;
  const b = $('#metodo-b').value;
  try {
    const datos = await pedir(`/api/comparar?q=${encodeURIComponent(q)}&k=10&a=${a}&b=${b}&corpus=${corpus}`);
    const idsA = datos.a.resultados.map((r) => r.doc_id);
    const idsB = datos.b.resultados.map((r) => r.doc_id);
    const comunes = idsA.filter((d) => idsB.includes(d)).length;
    $('#col-a').innerHTML = columna(datos.a, idsB, corpus);
    $('#col-b').innerHTML = columna(datos.b, idsA, corpus);
    const resumen = $('#resumen-comparar');
    resumen.hidden = false;
    resumen.textContent = idsA.length || idsB.length
      ? `${comunes} de los primeros 10 documentos aparecen en las dos listas. Los términos de cada fila muestran qué palabras de la consulta sostienen ese puesto.`
      : 'Ninguna palabra de la consulta aparece en el corpus.';
  } catch (e) {
    $('#col-a').innerHTML = `<p class="vacio">No se pudo comparar: ${escapar(e.message)}</p>`;
    $('#col-b').innerHTML = '';
  }
}

// ---------------------------------------------------------------------------
// Vista Métricas
// ---------------------------------------------------------------------------
let metricasCargadas = false;
async function cargarMetricas() {
  if (metricasCargadas) return;
  try {
    const datos = await pedir('/api/metricas');
    const etiquetas = { 'precision@10': 'P@10', 'recall@10': 'R@10', mrr: 'MRR', map: 'MAP', 'ndcg@10': 'nDCG@10' };
    $('#tablas-metricas').innerHTML = Object.values(datos.corpus).map((c) => {
      const metodos = Object.entries(c.metodos);
      const columnas = Object.keys(metodos[0][1]);
      const mejor = Object.fromEntries(columnas.map((m) => [m, Math.max(...metodos.map(([, v]) => v[m]))]));
      const filas = metodos.map(([n, v]) => `<tr><td>${NOMBRES[n]}</td>${columnas.map((m) =>
        `<td class="${v[m] === mejor[m] ? 'mejor' : ''}">${v[m].toFixed(3)}</td>`).join('')}</tr>`).join('');
      const barras = metodos.map(([n, v]) => `
        <div class="barra-p"><span>${NOMBRES[n]}</span>
          <div class="pista"><div style="width:${v['precision@10'] * 100}%;background:var(--${n})"></div></div>
          <span>${v['precision@10'].toFixed(3)}</span></div>`).join('');
      return `
        <section class="bloque-metricas">
          ${CLIP}
          <div>
            <h2>${escapar(c.nombre)}</h2>
            <p class="det">${c.n_documentos.toLocaleString('es-PE').replace(/[.,]/g, ' ')} documentos, ${c.n_consultas} consultas. Resaltado el mejor valor de cada columna.</p>
            <div class="tabla-caja"><table>
              <thead><tr><th>Método</th>${columnas.map((m) => `<th>${etiquetas[m] || m}</th>`).join('')}</tr></thead>
              <tbody>${filas}</tbody>
            </table></div>
          </div>
          <figure><figcaption>Precision@10 por método</figcaption>${barras}</figure>
        </section>`;
    }).join('');
    metricasCargadas = true;
  } catch (e) {
    $('#tablas-metricas').innerHTML = `<p class="vacio">${escapar(e.message)}</p>`;
  }
}

// ---------------------------------------------------------------------------
// Consultas de ejemplo según el corpus elegido
// ---------------------------------------------------------------------------
function pintarEjemplos() {
  document.querySelectorAll('.ejemplos').forEach((p) => {
    const destino = p.dataset.para;
    const corpus = destino === 'q' ? $('#corpus').value : $('#corpus2').value;
    const ejemplos = INFO.corpus.corpus[corpus].ejemplos;
    p.innerHTML = 'Prueba con ' + ejemplos.map((e, i) =>
      `${i === ejemplos.length - 1 ? ' o ' : i ? ', ' : ''}<button type="button" data-q="${escapar(e)}">${escapar(e)}</button>`).join('') + '.';
    p.querySelectorAll('button').forEach((b) => b.addEventListener('click', () => {
      $(`#${destino}`).value = b.dataset.q;
      destino === 'q' ? buscar() : comparar();
    }));
  });
}

async function iniciar() {
  const [corpus, salud] = await Promise.all([pedir('/api/corpus'), pedir('/api/salud')]);
  INFO = { corpus, salud };
  document.querySelectorAll('.sel-corpus').forEach((sel) => {
    sel.innerHTML = Object.entries(corpus.corpus).map(([id, c]) =>
      `<option value="${id}">${escapar(c.nombre)} (${salud.corpus[id].documentos.toLocaleString('es-PE').replace(/[.,]/g, ' ')} docs)</option>`).join('');
  });
  $('#salud').textContent = Object.values(salud.corpus).map((c) =>
    `${c.nombre}: ${c.documentos.toLocaleString('es-PE').replace(/[.,]/g, ' ')} documentos, vocabulario BM25 de ${c.vocabulario.bm25.toLocaleString('es-PE').replace(/[.,]/g, ' ')} raíces`).join('. ') + '.';

  $('#form-buscar').addEventListener('submit', buscar);
  $('#form-comparar').addEventListener('submit', comparar);
  $('#corpus').addEventListener('change', () => { $('#q').value = INFO.corpus.corpus[$('#corpus').value].ejemplos[0]; pintarEjemplos(); buscar(); });
  $('#corpus2').addEventListener('change', () => { $('#q2').value = INFO.corpus.corpus[$('#corpus2').value].ejemplos[0]; pintarEjemplos(); comparar(); });
  ['#metodo', '#k'].forEach((s) => $(s).addEventListener('change', () => buscar()));
  ['#metodo-a', '#metodo-b'].forEach((s) => $(s).addEventListener('change', () => comparar()));
  window.addEventListener('hashchange', mostrarVista);

  pintarEjemplos();
  mostrarVista();
  buscar();
  comparar();
}

iniciar().catch((e) => {
  $('#lista-buscar').innerHTML = `<p class="vacio">La API no respondió: ${escapar(e.message)}</p>`;
});
