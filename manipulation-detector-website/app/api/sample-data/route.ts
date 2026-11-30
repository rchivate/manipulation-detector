import { readFile } from 'node:fs/promises';
import path from 'node:path';

export async function GET(request: Request) {
  const example = new URL(request.url).searchParams.get('example');
  const samplePath = example === 'balanced'
    ? path.resolve(process.cwd(), '../model/manipulation_detector/data/manipulation-sample.csv')
    : path.resolve(process.cwd(), '../model/manipulation_detector/data/sample.csv');
  const filename = example === 'balanced'
    ? 'manipulation-sample.csv'
    : 'manipulation-synthetic.csv';
  const sample = await readFile(samplePath, 'utf8');
  return new Response(sample, {
    headers: {
      'Content-Type': 'text/csv; charset=utf-8',
      'Content-Disposition': `attachment; filename="${filename}"`,
      'Cache-Control': 'no-store',
    },
  });
}