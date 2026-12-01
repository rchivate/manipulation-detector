import { cp, mkdir, rm, symlink } from 'node:fs/promises';
import path from 'node:path';
import { spawnSync } from 'node:child_process';

const projectDirectory = process.cwd();
const repositoryDirectory = path.resolve(projectDirectory, '..');
const buildDirectory = path.join(repositoryDirectory, `.pages-build-${process.pid}`);
const publicSamplesDirectory = path.join(buildDirectory, 'public', 'samples');
const modelDataDirectory = path.resolve(projectDirectory, '..', 'model', 'manipulation_detector', 'data');
const sampleFiles = [
  ['sample.csv', 'sample.csv'],
  ['manipulation-sample.csv', 'manipulation-sample.csv'],
];

try {
  await mkdir(buildDirectory);
  await cp(projectDirectory, buildDirectory, {
    recursive: true,
    filter(source) {
      const relativePath = path.relative(projectDirectory, source);
      if (!relativePath) return true;
      const segments = relativePath.split(path.sep);
      return !segments.some((segment) => ['.git', '.next', 'node_modules', 'out'].includes(segment))
        && relativePath !== 'app/api'
        && !relativePath.startsWith(`app${path.sep}api${path.sep}`)
        && !relativePath.startsWith('.pages-build-');
    },
  });
  await mkdir(publicSamplesDirectory, { recursive: true });
  for (const [source, destination] of sampleFiles) {
    await cp(path.join(modelDataDirectory, source), path.join(publicSamplesDirectory, destination));
  }
  await symlink(path.join(projectDirectory, 'node_modules'), path.join(buildDirectory, 'node_modules'), 'junction');

  const result = spawnSync(
    process.execPath,
    [path.join(projectDirectory, 'node_modules', 'next', 'dist', 'bin', 'next'), 'build', '--webpack'],
    {
      cwd: buildDirectory,
      stdio: 'inherit',
      env: {
        ...process.env,
        GITHUB_PAGES: 'true',
        NEXT_PUBLIC_BASE_PATH: '/manipulation-detector',
        NEXT_PUBLIC_STATIC_EXPORT: 'true',
      },
    },
  );

  if (result.error) throw result.error;
  if (result.status !== 0) throw new Error(`Next.js static build failed with exit code ${result.status ?? 'unknown'}.`);

  const outputDirectory = path.join(projectDirectory, 'out');
  await rm(outputDirectory, { recursive: true, force: true });
  await cp(path.join(buildDirectory, 'out'), outputDirectory, { recursive: true });
} finally {
  await rm(buildDirectory, { recursive: true, force: true });
}
