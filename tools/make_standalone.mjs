// usage: node tools/make_standalone.mjs [folder]     (default: standalone/)
// Puts the web demo, the JS runtime, the networks, the character and the rig map side by side in one
// folder that refers to nothing outside itself. It works from any web server and at any path. Opened
// straight from disk, where browsers refuse to load modules and neighbouring files, the page uses
// offline.js, which holds the same scripts and files in one. Run this again after changing either.
import { copyFileSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { basename, join } from 'node:path';
import { fileURLToPath } from 'node:url';

const root = fileURLToPath(new URL('../', import.meta.url)), out = process.argv[2] ?? join(root, 'standalone');
const read = (path) => readFileSync(join(root, path), 'utf8');
const DATA = ['build/MODEL.BIN', 'assets/DEFAULT.GLB', 'assets/RIGMAP.JSON'];
// Each after the ones it imports; index.js gets a name that says what it is
const SCRIPTS = [
  'src/gp/math.js', 'src/gp/glb.js', 'src/runtime/js/model.js', 'src/runtime/js/rig.js', 'src/runtime/js/world.js',
  'src/runtime/js/ragdoll.js', 'src/runtime/js/index.js', 'examples/web/detail.js', 'examples/web/renderer.js',
  'examples/web/walker.js',
  'examples/web/scenes.js', 'examples/web/crew.js', 'examples/web/brain.js', 'examples/web/main.js',
];
const nameOf = (path) => (basename(path) === 'index.js' ? 'openphoria.js' : basename(path));

function replace(text, from, to) {
  if (text.split(from).length !== 2) throw new Error(`make_standalone.mjs is out of date: expected exactly one "${from}"`);
  return text.replace(from, () => to);
}

// The script with its imports and files next to it
function flatten(path) {
  let text = read(path).replace(/(from ')([^']+)(')/g, (_, a, file, b) => `${a}./${nameOf(file)}${b}`);
  if (basename(path) === 'main.js') {
    for (const file of DATA) text = replace(text, `'${file}'`, `'${basename(file)}'`);
    text = replace(text, 'new URL(`../../${path}`, import.meta.url)', 'new URL(path, import.meta.url)');
    text = replace(text, 'Start the demo with: node examples/web/serve.mjs', 'It belongs in the same folder as index.html.');
  }
  return text;
}

// A module as a function that returns its exports
function wrap(name, text) {
  const id = (file) => `$${file.replace('.js', '')}`, exported = [];
  let body = text
    .replace(/^import \{([^}]*)\} from '\.\/([^']+)';/gm, (_, names, file) => `const {${names.replace(/ as /g, ': ')}} = ${id(file)};`)
    .replace(/^export \{([^}]*)\} from '\.\/([^']+)';/gm, (_, names, file) => {
      for (const n of names.split(',').map((s) => s.trim()).filter(Boolean)) exported.push(`${n}: ${id(file)}.${n}`);
      return '';
    })
    .replace(/^export ((?:async )?(?:const|function|class) (\w+))/gm, (_, declaration, n) => {
      exported.push(n);
      return declaration;
    });
  if (name === 'main.js') body = replace(body, 'fetch(new URL(path, import.meta.url))', 'embedded(path)');
  if (/^(import|export) |import\.meta/m.test(body)) throw new Error(`make_standalone.mjs cannot bundle this part of ${name}`);
  return `// ---- ${name}\nconst ${id(name)} = (() => {\n${body}\nreturn { ${exported.join(', ')} };\n})();\n`;
}

mkdirSync(out, { recursive: true });
const parts = [
  '// Made by tools/make_standalone.mjs. Used only when index.html is opened straight from disk.',
  '(() => {',
  "'use strict';",
  'const FILES = {',
];
for (const file of DATA) {
  copyFileSync(join(root, file), join(out, basename(file)));
  parts.push(`'${basename(file)}': '${readFileSync(join(root, file)).toString('base64')}',`);
}
parts.push('};', 'const embedded = (path) => new Response(Uint8Array.from(atob(FILES[path]), (c) => c.charCodeAt(0)));');
for (const path of SCRIPTS) {
  const text = flatten(path);
  writeFileSync(join(out, nameOf(path)), text);
  parts.push(wrap(nameOf(path), text));
}
parts.push('})();', '');
writeFileSync(join(out, 'offline.js'), parts.join('\n'));

// The page, with a loader in place of its module script
const LOADER = `<script>
const script = document.createElement('script');
if (location.protocol === 'file:') script.src = 'offline.js';
else { script.type = 'module'; script.src = 'main.js'; }
script.onerror = () => showMessage(script.getAttribute('src') + ' could not be loaded. It belongs in the same folder as index.html.', true);
document.body.append(script);
</script>`;
const html = read('examples/web/index.html'), start = html.indexOf('<script type="module"'), end = html.indexOf('</script>', start) + 9;
const advice = html.indexOf("  if (location.protocol === 'file:') {"), after = html.indexOf('</script>', advice);  // not to do what works here
if (start < 0 || advice < 0 || after > start) throw new Error('make_standalone.mjs is out of date: index.html has changed');
writeFileSync(join(out, 'index.html'), html.slice(0, advice) + html.slice(after, start) + LOADER + html.slice(end));
copyFileSync(join(root, 'LICENSE'), join(out, 'LICENSE'));
console.log(`wrote ${out}`);
