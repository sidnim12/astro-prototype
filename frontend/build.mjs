import { build } from 'esbuild';
import { copyFile, mkdir } from 'node:fs/promises';
await build({
  entryPoints: ['src/index.jsx'],
  bundle: true,
  outfile: 'dist/zenith.js',
  format: 'esm',
  platform: 'browser',
  target: ['es2022'],
  minify: true,
  legalComments: 'eof',
  define: { 'process.env.NODE_ENV': '"production"' },
  jsx: 'automatic',
});
await mkdir('dist', { recursive: true });
await copyFile('node_modules/@fontsource-variable/inter/files/inter-latin-wght-normal.woff2', 'dist/inter-latin.woff2');
await copyFile('node_modules/@fontsource-variable/inter/LICENSE', 'dist/INTER-LICENSE.txt');
console.log('Built the local React component. No CDN or frontend server is needed.');
