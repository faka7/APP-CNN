import 'dart:async';
import 'dart:math' as math;
import 'dart:typed_data';

import 'package:flutter/services.dart' show rootBundle;
import 'package:tflite_flutter/tflite_flutter.dart' as tfl;

class LabelScore {
  final String label;
  final double confidence; // 0..1
  const LabelScore(this.label, this.confidence);
}

class RecognitionResult {
  final String label; // Mejor etiqueta
  final double confidence; // Probabilidad 0..1 del mejor
  final List<LabelScore> scores; // Lista completa o top-K de etiquetas con prob.
  const RecognitionResult(this.label, this.confidence, {this.scores = const []});
}

class FaceRecognizer {
  tfl.Interpreter? _interpreter;
  late List<String> _labels;
  late bool _isQuantized;
  late List<int> _inputShape; // [1,H,W,C]
  late List<int> _outputShape; // [1,N] o [N]
  double _outScale = 1.0;
  int _outZeroPoint = 0;
  String? _loadError;

  // Ajusta los nombres si usas distintos
  static const String _modelAsset = 'assets/models/modelo_final.tflite';
  static const String _labelsAsset = 'assets/labels/labels_final.txt';

  Future<void> load() async {
    // Cargar labels
    final labelsStr = await rootBundle.loadString(_labelsAsset);
    _labels = labelsStr.split('\n').where((e) => e.trim().isNotEmpty).toList();

    // Cargar modelo
    _loadError = null;
    try {
      // Intento 1: cargar bytes y abrir con NNAPI (rápido si es compatible)
      final data = await rootBundle.load(_modelAsset);
      final options1 = tfl.InterpreterOptions()
        ..threads = 2
        ..useNnApiForAndroid = true;
      _interpreter = await tfl.Interpreter.fromBuffer(
        data.buffer.asUint8List(),
        options: options1,
      );
    } catch (e1) {
      try {
        // Intento 2: fallback CPU (sin NNAPI/Delegates)
        final data = await rootBundle.load(_modelAsset);
        final options2 = tfl.InterpreterOptions()..threads = 2;
        _interpreter = await tfl.Interpreter.fromBuffer(
          data.buffer.asUint8List(),
          options: options2,
        );
      } catch (e2) {
        // Intento 3: fallback a fromAsset por si falla resolución de buffer
        try {
          _interpreter = await tfl.Interpreter.fromAsset(
            _modelAsset,
            options: tfl.InterpreterOptions()..threads = 2,
          );
        } catch (e3) {
          _loadError = e3.toString();
          _interpreter = null;
          return;
        }
      }
    }

    // Capturar tipos y formas para adaptación dinámica
    final inputTensor = _interpreter!.getInputTensor(0);
    final outputTensor = _interpreter!.getOutputTensor(0);
    _inputShape = inputTensor.shape; // e.g., [1,160,160,3]
    _outputShape = outputTensor.shape; // e.g., [1,4]
  // Consideramos cuantizado si tiene escala distinta de 0
  _isQuantized = inputTensor.params.scale != 0.0;
    final params = outputTensor.params;
    _outScale = params.scale;
    _outZeroPoint = params.zeroPoint;

    // Warmup con tipo real
    final inElems = _inputShape.reduce((a, b) => a * b);
    final outElems = _outputShape.reduce((a, b) => a * b);
    if (_isQuantized) {
      final warmIn = Uint8List(inElems).reshape(_inputShape);
      final warmOut = Uint8List(outElems).reshape(_outputShape);
      _interpreter!.run(warmIn, warmOut);
    } else {
      final warmIn = Float32List(inElems).reshape(_inputShape);
      final warmOut = Float32List(outElems).reshape(_outputShape);
      _interpreter!.run(warmIn, warmOut);
    }
  }

  Future<RecognitionResult> infer(Uint8List rgb160x160) async {
    final interpreter = _interpreter;
    if (interpreter == null) {
      return RecognitionResult(
        _loadError != null ? 'Error: $_loadError' : 'Modelo no cargado',
        0.0,
      );
    }

    // Validar forma esperada
    final h = _inputShape.length >= 4 ? _inputShape[1] : 160;
    final w = _inputShape.length >= 4 ? _inputShape[2] : 160;
    final c = _inputShape.length >= 4 ? _inputShape[3] : 3;
    if (w != 160 || h != 160 || c != 3) {
      return RecognitionResult('Entrada ${w}x${h}x${c}', 0.0);
    }

    // Armar input según tipo
    final expectedLen = w * h * c;
    dynamic input;
    if (_isQuantized) {
      final bytes = Uint8List(expectedLen);
      final copyLen = math.min(expectedLen, rgb160x160.length);
      bytes.setRange(0, copyLen, rgb160x160);
      // Relleno restante queda en 0 si source < expected
      input = bytes.reshape(_inputShape);
    } else {
      final floats = Float32List(expectedLen);
      final copyLen = math.min(expectedLen, rgb160x160.length);
      for (int i = 0; i < copyLen; i++) {
        floats[i] = rgb160x160[i] / 255.0;
      }
      // Si falta, queda en 0
      input = floats.reshape(_inputShape);
    }

    // Salida
    final outElems = _outputShape.reduce((a, b) => a * b);
  final outParams = interpreter.getOutputTensor(0).params;
    dynamic output;
    if (outParams.scale != 0.0) {
      output = Uint8List(outElems).reshape(_outputShape);
    } else {
      output = Float32List(outElems).reshape(_outputShape);
    }

    interpreter.run(input, output);

    // Vector de puntuaciones como double
    List<double> scores;
    final vec = _outputShape.length == 2 ? output[0] : output;
    if (vec is Uint8List) {
      // de-quantizar
      scores = List<double>.generate(vec.length, (i) => _outScale * (vec[i] - _outZeroPoint));
    } else if (vec is Float32List) {
      scores = vec.map((e) => e.toDouble()).toList();
    } else if (vec is List) {
      scores = vec.map((e) => (e as num).toDouble()).toList();
    } else {
      return RecognitionResult('Salida desconocida', 0.0);
    }

    int bestIdx = 0;
    double bestScore = -1;
    for (int i = 0; i < scores.length; i++) {
      if (scores[i] > bestScore) {
        bestScore = scores[i];
        bestIdx = i;
      }
    }

    final labelIdx = bestIdx.clamp(0, math.max(0, _labels.length - 1)).toInt();
    final label = _labels.isNotEmpty ? _labels[labelIdx] : 'Desconocido';

    // Calcular probabilidades para todas las clases
    final maxV = scores.reduce((a, b) => a > b ? a : b);
    final minV = scores.reduce((a, b) => a < b ? a : b);
    final looksLikeProb = maxV <= 1.0 && minV >= 0.0;
    late List<double> probs;
    if (looksLikeProb) {
      // Normaliza a suma 1 por seguridad
      final sum = scores.fold(0.0, (a, b) => a + b);
      probs = sum > 0 ? scores.map((s) => s / sum).toList() : scores.map((s) => s.clamp(0.0, 1.0)).toList();
    } else {
      final shift = maxV;
      final exps = scores.map((s) => math.exp(s - shift)).toList();
      final sum = exps.fold(0.0, (a, b) => a + b);
      probs = sum == 0 ? List<double>.filled(scores.length, 0.0) : exps.map((e) => e / sum).toList();
    }

    // Armar lista de etiquetas con prob y ordenar desc
    final items = <LabelScore>[];
    for (int i = 0; i < probs.length && i < _labels.length; i++) {
      items.add(LabelScore(_labels[i], probs[i]));
    }
    items.sort((a, b) => b.confidence.compareTo(a.confidence));

    final conf = items.isNotEmpty ? items.first.confidence : 0.0;
    return RecognitionResult(label, conf, scores: items);
  }

  void dispose() {
    _interpreter?.close();
    _interpreter = null;
  }
}
