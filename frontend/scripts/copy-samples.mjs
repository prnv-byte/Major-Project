// Copies the demo records from client/sample_records/ into public/samples/ (so the "Load example" menu works)
// and writes a manifest. The samples are rows of the public datasets; they are not config. Safe to run repeatedly.
import { cpSync, existsSync, mkdirSync, readdirSync, rmSync, writeFileSync } from 'node:fs'
import { dirname, join } from 'node:path'
import { fileURLToPath } from 'node:url'

const here = dirname(fileURLToPath(import.meta.url))
const src = join(here, '..', '..', 'client', 'sample_records')
const dst = join(here, '..', 'public', 'samples')
rmSync(dst, { recursive: true, force: true })
mkdirSync(dst, { recursive: true })
const manifest = {}
if (existsSync(src)) {
  for (const domain of readdirSync(src)) {
    const files = readdirSync(join(src, domain)).filter((f) => f.endsWith('.json'))
    if (!files.length) continue
    mkdirSync(join(dst, domain), { recursive: true })
    files.forEach((f) => cpSync(join(src, domain, f), join(dst, domain, f)))
    manifest[domain] = files.map((f) => f.replace(/\.json$/, '')).sort()
  }
}
writeFileSync(join(dst, 'manifest.json'), JSON.stringify(manifest, null, 2))
console.log('samples:', JSON.stringify(manifest))
