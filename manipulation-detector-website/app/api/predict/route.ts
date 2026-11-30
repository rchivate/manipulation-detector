import { spawn } from 'node:child_process';
import path from 'node:path';

const maxUploadSize = 25 * 1024 * 1024;
const modelDirectory = path.resolve(process.cwd(), '../model/manipulation_detector');
const python = process.env.MODEL_PYTHON || process.env.PYTHON || 'python';

async function runModel(csv: string, health = false) {
  const output = await new Promise<string>((resolve, reject) => {
    const child = spawn(/*turbopackIgnore: true*/ python, ['-m', 'src.web_predict', ...(health ? ['--health'] : [])], {
      cwd: modelDirectory,
      windowsHide: true,
    });
    let stdout = '';
    let stderr = '';
    let settled = false;
    const timeout = setTimeout(() => child.kill(), 120_000);

    child.stdout.setEncoding('utf8');
    child.stderr.setEncoding('utf8');
    child.stdout.on('data', (chunk: string) => {
      stdout += chunk;
      if (stdout.length > 10 * 1024 * 1024) child.kill();
    });
    child.stderr.on('data', (chunk: string) => { stderr += chunk; });
    child.on('error', (error) => {
      if (!settled) {
        settled = true;
        clearTimeout(timeout);
        reject(error);
      }
    });
    child.on('close', (code) => {
      clearTimeout(timeout);
      if (settled) return;
      settled = true;
      if (code === 0) resolve(stdout);
      else reject(new Error(stderr.trim() || 'The local model process failed.'));
    });
    child.stdin.end(csv);
  });

  return JSON.parse(output) as Record<string, unknown>;
}

export async function GET() {
  try {
    const health = await runModel('', true);
    const details = await new Promise<string>((resolve, reject) => {
      const child = spawn(
        /*turbopackIgnore: true*/ python,
        ['-c', "import json; from src.model import ManipulationDetector; p=ManipulationDetector().load_model(); tf=p.named_steps['tfidf']; clf=p.named_steps['classifier']; terms=tf.get_feature_names_out(); result={}; [(result.setdefault(str(label), [{'phrase': str(terms[index]), 'weight': round(float(clf.coef_[class_index][index]), 4)} for index in sorted(range(len(clf.coef_[class_index])), key=lambda i: clf.coef_[class_index][i], reverse=True)[:8]])) for class_index,label in enumerate(clf.classes_)]; print(json.dumps(result))"],
        { cwd: modelDirectory, windowsHide: true },
      );
      let stdout = '';
      let stderr = '';
      child.stdout.setEncoding('utf8');
      child.stderr.setEncoding('utf8');
      child.stdout.on('data', (chunk: string) => { stdout += chunk; });
      child.stderr.on('data', (chunk: string) => { stderr += chunk; });
      child.on('close', (code) => {
        if (code === 0) resolve(stdout);
        else reject(new Error(stderr.trim() || 'Unable to inspect model features.'));
      });
    });
    const keyFeatures = JSON.parse(details) as Record<string, Array<{ phrase: string; weight: number }>>;
    return Response.json({ configured: true, ...health, keyFeatures });
  } catch (error) {
    const detail = error instanceof Error ? error.message : 'Unable to start the local model.';
    return Response.json({ configured: false, error: detail }, { status: 503 });
  }
}

export async function POST(request: Request) {
  if (request.headers.get('content-type')?.includes('application/json')) {
    const body = await request.json() as { text?: unknown; threshold?: unknown };
    const text = typeof body.text === 'string' ? body.text.trim() : '';
    const threshold = typeof body.threshold === 'number' ? body.threshold : 0.25;
    if (!text) {
      return Response.json({ error: 'Enter a nonempty phrase to analyze.' }, { status: 400 });
    }
    if (text.length > 10_000) {
      return Response.json({ error: 'The custom phrase is limited to 10,000 characters.' }, { status: 400 });
    }
    if (!Number.isFinite(threshold) || threshold < 0 || threshold > 1) {
      return Response.json({ error: 'Threshold must be between 0 and 1.' }, { status: 400 });
    }

    try {
      const escapedText = text.replaceAll('"', '""');
      const prediction = await runModel(`text\n"${escapedText}"\n`);
      const result = prediction as {
        predictions?: Array<Record<string, unknown>>;
      };
      const first = result.predictions?.[0];
      if (!first) {
        return Response.json({ error: 'The model did not return a prediction.' }, { status: 503 });
      }

      const confidence = typeof first.confidence === 'number' ? first.confidence : 0;
      const topCandidate = typeof first.top_candidate === 'string' ? first.top_candidate : 'uncertain';
      const label = confidence >= threshold ? first.label : 'uncertain';
      return Response.json({
        ...first,
        label,
        top_candidate: topCandidate,
      }, { headers: { 'Cache-Control': 'no-store' } });
    } catch (error) {
      const detail = error instanceof Error ? error.message : 'The local model could not analyze this phrase.';
      return Response.json({ error: detail }, { status: 503 });
    }
  }

  const formData = await request.formData();
  const file = formData.get('file');
  if (!(file instanceof File)) {
    return Response.json({ error: 'Attach a CSV file under the "file" field.' }, { status: 400 });
  }
  if (!file.name.toLowerCase().endsWith('.csv')) {
    return Response.json({ error: 'Only CSV files are supported.' }, { status: 400 });
  }
  if (file.size > maxUploadSize) {
    return Response.json({ error: 'The file exceeds the 25 MB upload limit.' }, { status: 413 });
  }

  try {
    const prediction = await runModel(await file.text());
    return Response.json(prediction, { headers: { 'Cache-Control': 'no-store' } });
  } catch (error) {
    const detail = error instanceof Error ? error.message : 'The local model could not analyze this CSV.';
    const isCsvError = detail.includes('CSV') || detail.includes('text column') || detail.includes('500 rows');
    return Response.json({ error: detail }, { status: isCsvError ? 400 : 503 });
  }
}