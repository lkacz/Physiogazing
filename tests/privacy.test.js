const { test } = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const { execFileSync } = require('node:child_process');

const root = path.resolve(__dirname, '..');
const allowed = new Set([
  'README.md', '.gitignore', 'index.html', 'styles.css', 'app.js', 'engine.js',
  'docs/desktop.md', 'docs/protocol.md', 'assets/preview.png',
  'tests/engine.test.js', 'tests/privacy.test.js',
  'assets/evidence.png', 'evidence.js', 'review.js', 'benchmark.js',
  'docs/results.md', 'docs/native.md', 'tests/evidence.test.js',
  'docs/native.json', 'tests/native.test.js', 'tests/appraisal.test.js', 'appraisal.js',
  'docs/appraisal.md', 'assets/appraisal.png', 'assets/desktop.png',
  'docs/transfer.md', 'assets/transfer.png', 'transfer.js', 'tests/transfer.test.js',
]);

function walk(dir = '') {
  return fs.readdirSync(path.join(root, dir), { withFileTypes: true }).flatMap(entry => {
    if (!dir && entry.name === '.git') return [];
    const name = path.posix.join(dir, entry.name);
    assert(!entry.isSymbolicLink(), 'Remove symlinks before publishing');
    return entry.isDirectory() ? walk(name) : [name];
  });
}

function inventory() {
  // An extracted copy may be inside another repository. Never discover Git upwards.
  const git = fs.lstatSync(path.join(root, '.git'), { throwIfNoEntry: false });
  if (!git) return walk();
  assert(git.isDirectory(), 'Expected a standalone Git directory');
  const list = execFileSync('git', ['--git-dir=.git', '--work-tree=.', 'ls-files', '--stage', '-z'],
    { cwd: root, encoding: 'utf8' });
  return list.split('\0').filter(Boolean).map(row => {
    assert(/^100(?:644|755) [a-f0-9]+ 0\t/.test(row), 'Only regular, merged files are allowed');
    return row.slice(row.indexOf('\t') + 1);
  });
}

const sensitiveName = /(?:^|\/)(?:\.env\b|credentials\b|private[_-])|\.(?:csv|tsv|edf|adicht|h5|mat|xlsx?|sqlite|zip|mkv|wmv|mp4|pem|key|pfx)$/i;
const secret = /-{5}BEGIN (?:[A-Z]+ )?PRIVATE KEY|(?:gh[pousr]_|github_pat_|glpat-|xox[baprs]-|sk_live_|sk-)[\w-]{20,}|(?:AKIA|ASIA)[A-Z0-9]{16}/i;
const credential = /(?:api[_-]?key|password|access[_-]?token)["']?\s*[:=]\s*["'][^\s"']{8,}/i;
const workstation = /\b[a-z]:[\\/]|\/(?:home|users|mnt|volumes)\/|\\\\[\w.-]+\\[\w.-]+/i;

function readPublicFile(name) {
  assert(!sensitiveName.test(name), 'Research or credential file found');
  assert(allowed.has(name), 'Unexpected file. Review the release inventory locally.');
  const file = path.join(root, name);
  assert(!fs.lstatSync(path.dirname(file)).isSymbolicLink(), 'Linked directory');
  const info = fs.lstatSync(file);
  assert(info.isFile() && info.size <= 3_000_000, 'Expected a regular file up to 3 MB');
  return fs.readFileSync(file);
}

test('Only reviewed preview files with no obvious credentials or local paths', () => {
  const names = inventory();
  assert.equal(names.length, allowed.size, 'Expected the complete preview inventory');
  for (const name of names) {
    const bytes = readPublicFile(name);
    if (name.startsWith('assets/')) {
      assert(bytes.subarray(0, 8).equals(Buffer.from('89504e470d0a1a0a', 'hex')), 'Expected a PNG');
      continue;
    }
    const text = bytes.toString('utf8');
    assert(!text.includes('\0') && !text.includes('\uFFFD'), 'Expected UTF-8 text');
    assert(![secret, credential, workstation].some(pattern => pattern.test(text)),
      'Review sensitive text in ' + name);
  }
});

test('The page loads local code only and has no submission or network hooks', () => {
  const scripts = /<script(?:\s+(?:defer|type=["']module["']))*\s+src=["'](?:\.\/)?(?:app|engine|evidence|review|appraisal|transfer)\.js["'](?:\s+(?:defer|type=["']module["']))*\s*>\s*<\/script\s*>/gi;
  const active = /<\s*(?:script|iframe|form|object|embed)\b|<[\w-]+[^>]*\son[a-z]+\s*=|javascript\s*:|(?:src|href|action)\s*=\s*["']?\s*(?:https?:|\/\/|data:)/i;
  const network = /\b(?:fetch|sendBeacon|import|importScripts|eval|Function)\s*\(|\b(?:XMLHttpRequest|WebSocket|EventSource|RTCPeerConnection|SharedWorker|Worker|serviceWorker)\b/;
  const external = /\b(?:import|from)\s*["'](?!\.\/(?:app|engine)\.js["'])|@import\b|url\(\s*["']?(?:https?:|\/\/)/i;
  for (const name of inventory()) {
    if (!['index.html', 'styles.css', 'app.js', 'engine.js', 'review.js', 'evidence.js','appraisal.js', 'transfer.js'].includes(name)) continue;
    const text = readPublicFile(name).toString('utf8');
    if (name === 'index.html') {
      assert(/<meta\s+http-equiv="Content-Security-Policy"\s+content="[^"]*\bconnect-src\s+'none'\s*[;"]/i.test(text),
        'The page must block browser connections');
    }
    const source = name === 'index.html' ? text.replace(scripts, '') : text;
    assert(!active.test(source) && !network.test(source) && !external.test(source),
      'Check active content in ' + name);
  }
});
