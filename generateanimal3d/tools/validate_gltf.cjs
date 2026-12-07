const fs = require('node:fs');
const path = require('node:path');
const [root, modulePath, ...args] = process.argv.slice(2);
const characterOnly = args[0] === '--character-only';
const animals = characterOnly ? args.slice(1) : args;
const filenames = characterOnly ? ['character.glb'] : ['character.glb', 'character_static.glb'];
const validator = require(modulePath);
(async () => {
  const reports = [];
  for (const animal of animals) {
    for (const name of filenames) {
      const target = path.join(root, 'exports', animal, name);
      const result = await validator.validateBytes(new Uint8Array(fs.readFileSync(target)), {uri: name});
      fs.writeFileSync(path.join(root, 'reports', `gltf-${animal}-${name}.json`), JSON.stringify(result, null, 2));
      reports.push({animal, file: name, errors: result.issues.numErrors, warnings: result.issues.numWarnings});
    }
  }
  const result = {passed: reports.every(r => r.errors === 0 && r.warnings === 0), files: reports};
  fs.writeFileSync(path.join(root, 'reports', 'gltf-validation.json'), JSON.stringify(result, null, 2));
  console.log(JSON.stringify(result));
  if (!result.passed) process.exitCode = 1;
})().catch(error => {console.error(error); process.exitCode = 1;});
