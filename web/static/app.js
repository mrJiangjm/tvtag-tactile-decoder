'use strict';
const form = document.getElementById('tag-form');
const button = document.getElementById('generate');
const result = document.getElementById('result');
const title = document.getElementById('result-title');
const message = document.getElementById('result-message');
const downloads = document.getElementById('downloads');
const preview = document.getElementById('preview');
const grid = document.getElementById('grid-size');
const size = document.getElementById('tape-size');
grid.addEventListener('change', () => { size.value = Number((Number(grid.value) * 10).toFixed(3)); });
form.addEventListener('submit', async (event) => {
  event.preventDefault();
  if (!form.reportValidity()) return;
  const data = Object.fromEntries(new FormData(form).entries());
  if (Math.abs(Number(data.tape_size) - 10 * Number(data.grid_size)) > 0.000001) {
    size.setCustomValidity('Coding-region side must equal 10 times grid spacing.');
    size.reportValidity();
    return;
  }
  result.hidden = false;
  result.className = 'result loading';
  title.textContent = 'Generating your tag';
  message.textContent = 'Building the white base, black inserts and matching pattern files…';
  downloads.replaceChildren();
  preview.hidden = true;
  button.disabled = true;
  button.textContent = 'Generating…';
  try {
    const response = await fetch('/generate', {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(data)});
    const payload = await response.json();
    if (!response.ok || !payload.success) throw new Error(payload.error || 'Generation failed.');
    result.className = 'result success';
    title.textContent = 'Tag files are ready';
    const summary = payload.summary;
    message.textContent = `${summary.dots} dots · ${summary.encoding} encoding · ${summary.window_size} × ${summary.window_size} decoding · ${summary.plate_mm.toFixed(2)} mm plate. Merge decoder_config.yaml into your live configuration; calibrate camera spacing separately.`;
    const labels = {'tag.zip': 'Download all files', 'white.stl': 'White base STL', 'black.stl': 'Black insert STL', 'metadata.json': 'Pattern metadata', 'decoder_config.yaml': 'Decoder settings'};
    for (const [filename, text] of Object.entries(labels)) {
      const link = document.createElement('a');
      link.href = payload.files[filename];
      link.textContent = text;
      link.className = filename === 'tag.zip' ? 'download primary' : 'download';
      downloads.appendChild(link);
    }
    preview.src = payload.preview;
    preview.hidden = false;
  } catch (error) {
    result.className = 'result error';
    title.textContent = 'Could not generate this tag';
    message.textContent = error.message;
  } finally {
    button.disabled = false;
    button.textContent = 'Generate tag files';
  }
});
size.addEventListener('input', () => size.setCustomValidity(''));
grid.addEventListener('input', () => size.setCustomValidity(''));
