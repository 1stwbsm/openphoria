// Tiny static server for the demo, rooted at the repository: node examples/web/serve.mjs [port]
import { createReadStream } from 'node:fs';
import { realpath, stat } from 'node:fs/promises';
import { createServer } from 'node:http';
import { extname, join, sep } from 'node:path';
import { fileURLToPath } from 'node:url';

const root = await realpath(fileURLToPath(new URL('../../', import.meta.url)));
const port = Number(process.argv[2] ?? process.env.PORT ?? 8080);
const types = {
  '.html': 'text/html; charset=utf-8', '.css': 'text/css; charset=utf-8',
  '.js': 'text/javascript; charset=utf-8', '.mjs': 'text/javascript; charset=utf-8',
  '.json': 'application/json; charset=utf-8', '.md': 'text/plain; charset=utf-8',
  '.glb': 'model/gltf-binary', '.png': 'image/png', '.svg': 'image/svg+xml',
};

// The file for a URL path, or null when it is hidden, missing or outside the root (also through symlinks).
async function resolveFile(pathname) {
  try {
    const path = decodeURIComponent(pathname);
    if (/[\\\0]/.test(path) || path.split('/').some((part) => part.startsWith('.'))) return null;
    let file = await realpath(join(root, path));
    if ((await stat(file)).isDirectory()) file = await realpath(join(file, 'index.html'));
    const info = await stat(file);
    return file.startsWith(root + sep) && info.isFile() ? { file, size: info.size } : null;
  } catch {
    return null;
  }
}

const server = createServer(async (req, res) => {
  const end = (status, headers = {}) => res.writeHead(status, headers).end(`${status}\n`);
  if (req.method !== 'GET' && req.method !== 'HEAD') return end(405, { Allow: 'GET, HEAD' });
  const [pathname, query] = req.url.split(/\?(.*)/s);
  // A directory needs its trailing slash, or the relative URLs in its index.html break.
  if (pathname === '/' || pathname === '/examples/web') {
    return end(302, { Location: '/examples/web/' + (query ? `?${query}` : '') });
  }
  const found = await resolveFile(pathname);
  if (!found) return end(404);
  res.writeHead(200, {
    'Content-Type': types[extname(found.file).toLowerCase()] ?? 'application/octet-stream',
    'Content-Length': found.size,
    'Cache-Control': 'no-cache',
    'X-Content-Type-Options': 'nosniff',
  });
  if (req.method === 'HEAD') return res.end();
  createReadStream(found.file).on('error', () => res.destroy()).pipe(res);
});

server.on('error', (error) => {
  console.error(error.code === 'EADDRINUSE'
    ? `Port ${port} is in use. Try: node examples/web/serve.mjs ${port + 1}` : error.message);
  process.exit(1);
});
server.listen(port, '127.0.0.1', () => {
  console.log(`openphoria demo: http://127.0.0.1:${server.address().port}/examples/web/`);
});
