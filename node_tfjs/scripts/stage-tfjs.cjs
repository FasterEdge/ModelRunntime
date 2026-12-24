const fs = require('fs');
const path = require('path');

if (process.platform !== 'win32') {
  process.exit(0);
}

const packageRoot = path.resolve(__dirname, '..');
const tfjsRoot = path.join(packageRoot, 'node_modules', '@tensorflow', 'tfjs-node');
const source = path.join(tfjsRoot, 'deps', 'lib', 'tensorflow.dll');
const libRoot = path.join(tfjsRoot, 'lib');

if (!fs.existsSync(source) || !fs.existsSync(libRoot)) {
  process.exit(0);
}

for (const entry of fs.readdirSync(libRoot)) {
  const bindingDir = path.join(libRoot, entry);
  const binding = path.join(bindingDir, 'tfjs_binding.node');
  if (!fs.statSync(bindingDir).isDirectory() || !fs.existsSync(binding)) {
    continue;
  }

  const target = path.join(bindingDir, 'tensorflow.dll');
  try {
    fs.unlinkSync(target);
  } catch {
    // The target is absent on the first install.
  }

  try {
    fs.symlinkSync(path.relative(bindingDir, source), target, 'file');
  } catch {
    fs.copyFileSync(source, target);
  }
}
