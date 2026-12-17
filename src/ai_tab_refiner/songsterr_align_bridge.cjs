'use strict';

/**
 * Bridge script that invokes songsterr-runner's own alphaTab + timing.js +
 * score-alignment.js engine to compute exact per-bar audio windows and write
 * sync_map.json for ai-tab-refiner.
 *
 * Usage:
 *   node songsterr_align_bridge.cjs <songsterrRunnerDir> <gpFile> <pcmF32File> <sampleRate> <outSyncMapJson>
 */

const fs = require('node:fs');
const path = require('node:path');

function main() {
  const [runnerDir, gpPath, pcmPath, srArg, outPath] = process.argv.slice(2);
  if (!runnerDir || !gpPath || !pcmPath || !srArg || !outPath) {
    console.error(
      'Usage: node songsterr_align_bridge.cjs <songsterrRunnerDir> <gpFile> <pcmF32File> <sampleRate> <outSyncMapJson>'
    );
    process.exit(2);
  }

  const sampleRate = Number(srArg);
  const notationDir = path.join(runnerDir, 'prototype', 'notation');
  const AT = require(path.join(notationDir, 'vendor', 'alphatab', 'alphaTab.min.js'));
  const T = require(path.join(notationDir, 'timing.js'));
  const SA = require(path.join(notationDir, 'score-alignment.js'));

  const gpBytes = fs.readFileSync(gpPath);
  const settings = new AT.Settings();
  settings.player.playTripletFeel = true;

  const score = AT.importer.ScoreLoader.loadScoreFromBytes(new Uint8Array(gpBytes), settings);
  const gen = new AT.midi.MidiFileGenerator(score, settings, new Proxy({}, { get: () => () => {} }));
  gen.generate();

  const timeline = T.timeline(gen.tickLookup.masterBars);
  const scoreData = SA.extractScoreFeatures(score, timeline, AT, settings);

  const rawBuf = fs.readFileSync(pcmPath);
  const pcm = new Float32Array(rawBuf.buffer, rawBuf.byteOffset, Math.floor(rawBuf.byteLength / 4));

  const result = SA.alignScoreToAudio(pcm, sampleRate, scoreData);

  const bars = timeline.bars.map((bar, playbackIdx) => {
    const startSec = T.scoreToVideo(bar.start, result.syncAnchors);
    const endSec = T.scoreToVideo(bar.end, result.syncAnchors);
    return {
      bar_index: bar.index,
      playback_index: playbackIdx,
      occurrence: bar.occurrence,
      start_sec: Math.round(startSec * 10000) / 10000,
      end_sec: Math.round(endSec * 10000) / 10000,
    };
  });

  const payload = {
    source: 'songsterr-runner/score-alignment.js',
    gp_file: path.resolve(gpPath),
    sample_rate: sampleRate,
    score_duration_sec: Math.round(timeline.duration * 10000) / 10000,
    tempo_ratio: result.tempoRatio,
    semitone_shift: result.semitoneShift,
    confidence: result.confidence,
    similarity_margin: result.similarityMargin,
    bars,
  };

  fs.mkdirSync(path.dirname(path.resolve(outPath)), { recursive: true });
  fs.writeFileSync(outPath, JSON.stringify(payload, null, 2), 'utf-8');
}

main();
