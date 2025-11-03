import 'dart:async';
// imports innecesarios removidos

import 'package:camera/camera.dart';
import 'package:flutter/material.dart';
import 'package:google_mlkit_face_detection/google_mlkit_face_detection.dart';
import 'package:permission_handler/permission_handler.dart';

import '../services/face_recognizer.dart';
import '../utils/image_utils.dart';

class RecognitionPage extends StatefulWidget {
  const RecognitionPage({super.key});

  @override
  State<RecognitionPage> createState() => _RecognitionPageState();
}

class _RecognitionPageState extends State<RecognitionPage> {
  CameraController? _cameraController;
  late final FaceDetector _faceDetector;
  late final FaceRecognizer _recognizer;

  bool _isProcessing = false;
  String _label = '—';
  double _confidence = 0.0;
  int _lastElapsedMs = 0;
  List<LabelScore> _others = const [];

  // Procesar solo 1 de cada N frames para ahorrar CPU
  static const int _processEveryNFrames = 3;
  int _frameCount = 0;
  static const double _cameraBoxFactor = 0.40; // tamaño relativo del cuadro de cámara respecto al ancho de pantalla
  static const double _cameraTopFactor = 0.42; // desplazamiento vertical desde arriba (fracción de altura)
  static const double _cameraTopOffsetPx = -60; // mover ~1cm arriba (en dp aprox)
  // Nombre se muestra dentro del cuadro celeste; ya no se usan factores externos

  @override
  void initState() {
    super.initState();
    _faceDetector = FaceDetector(
      options: FaceDetectorOptions(
        performanceMode: FaceDetectorMode.fast,
        enableContours: false,
        enableLandmarks: false,
        enableClassification: false,
      ),
    );
    _recognizer = FaceRecognizer();
    _init();
  }

  Future<void> _init() async {
    await _ensurePermissions();
    await _recognizer.load();
    await _initCamera();
  }

  Future<void> _ensurePermissions() async {
    final statuses = await [Permission.camera].request();
    if (statuses[Permission.camera] != PermissionStatus.granted) {
      if (mounted) {
        ScaffoldMessenger.of(context).showSnackBar(
          const SnackBar(content: Text('Permiso de cámara denegado')),
        );
      }
    }
  }

  Future<void> _initCamera() async {
    final cameras = await availableCameras();
    final camera = cameras.firstWhere(
      (c) => c.lensDirection == CameraLensDirection.front,
      orElse: () => cameras.first,
    );

    _cameraController = CameraController(
      camera,
      ResolutionPreset.low, // baja resolución para velocidad
      enableAudio: false,
      imageFormatGroup: ImageFormatGroup.yuv420,
    );

    await _cameraController!.initialize();
    if (!mounted) return;

    // Iniciar stream de imágenes
    await _cameraController!.startImageStream(_onCameraImage);
    setState(() {});
  }

  Future<void> _onCameraImage(CameraImage image) async {
    if (_isProcessing) return;
    _frameCount = (_frameCount + 1) % _processEveryNFrames;
    if (_frameCount != 0) return;

    _isProcessing = true;
    final sw = Stopwatch()..start();

    try {
      // Convertir a InputImage para ML Kit
      final inputImage = ImageUtils.inputImageFromCameraImage(
        image,
        _cameraController!.description.sensorOrientation,
        _cameraController!.description.lensDirection,
      );

      final faces = await _faceDetector.processImage(inputImage);
      if (faces.isEmpty) {
  _updateUI('Sin rostro', 0.0, sw.elapsedMilliseconds, const []);
        _isProcessing = false;
        return;
      }

      // Tomar la cara más grande
      final face = faces.reduce(
        (a, b) => a.boundingBox.size.area > b.boundingBox.size.area ? a : b,
      );

      // Obtener bytes RGB del frame y recortar el rostro
      final rgbBytes = ImageUtils.convertYUV420ToImageRGBBytes(image);
      final cropped = ImageUtils.cropRgb(
        rgbBytes: rgbBytes,
        imageWidth: image.width,
        imageHeight: image.height,
        rect: face.boundingBox,
        rotation: _cameraController!.description.sensorOrientation,
        mirror: _cameraController!.description.lensDirection == CameraLensDirection.front,
      );

      // Redimensionar a 160x160
      final resized = ImageUtils.resizeRgb(
        rgbBytes: cropped.bytes,
        srcWidth: cropped.width,
        srcHeight: cropped.height,
        dstWidth: 160,
        dstHeight: 160,
      );

      // Ejecutar reconocimiento
    final result = await _recognizer.infer(resized);
    final others = result.scores.length > 1
      ? result.scores.skip(1).take(3).toList()
      : <LabelScore>[];
    _updateUI(result.label, result.confidence, sw.elapsedMilliseconds, others);
    } catch (e) {
      // Muestra el mensaje de error para facilitar depuración
  _updateUI('Error: ${e.toString()}', 0.0, sw.elapsedMilliseconds, const []);
    } finally {
      _isProcessing = false;
    }
  }

  void _updateUI(String label, double conf, int elapsedMs, List<LabelScore> others) {
    if (!mounted) return;
    setState(() {
      _label = label;
      _confidence = conf;
      _lastElapsedMs = elapsedMs;
      _others = others;
    });
  }

  @override
  void dispose() {
    _cameraController?.dispose();
    _faceDetector.close();
    _recognizer.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
  final mq = MediaQuery.of(context);
  final size = mq.size;
  final screenW = size.width;
  final screenH = size.height;
  final safeBottom = mq.padding.bottom;
    final camSize = screenW * _cameraBoxFactor; // cuadrado
    final camIsReady = _cameraController?.value.isInitialized == true;
    final camAspect = camIsReady ? _cameraController!.value.aspectRatio : (3 / 4);
    final camPreview = camIsReady
        ? ClipRRect(
            borderRadius: BorderRadius.circular(12),
            child: FittedBox(
              fit: BoxFit.cover,
              child: SizedBox(
                width: camSize,
                height: camSize / camAspect,
                child: CameraPreview(_cameraController!),
              ),
            ),
          )
        : const Center(child: CircularProgressIndicator());

    return Scaffold(
      backgroundColor: Colors.black,
      appBar: AppBar(
        title: const Text('Reconocimiento Facial'),
        backgroundColor: Colors.transparent,
        foregroundColor: Colors.white,
        elevation: 0,
      ),
      body: Stack(
        fit: StackFit.expand,
        children: [
          // Fondo de pantalla 2
          Image.asset('assets/2.png', fit: BoxFit.cover),

          // Cámara (bajada más abajo)
          Positioned(
            top: screenH * _cameraTopFactor + _cameraTopOffsetPx,
            left: (screenW - camSize) / 2,
            child: SizedBox(width: camSize, height: camSize, child: camPreview),
          ),

          // (Nombre se moverá al cuadro celeste)

          // Cuadro celeste bebé con confianza, otros nombres y chip
          Positioned(
            left: 16,
            right: 16,
            bottom: 12 + safeBottom,
            child: Container(
              padding: const EdgeInsets.all(12),
              decoration: BoxDecoration(
                color: const Color(0xFFCCEEFF), // celeste bebé opaco (sólido)
                borderRadius: BorderRadius.circular(12),
                boxShadow: [
                  BoxShadow(color: Colors.black.withOpacity(0.1), blurRadius: 8, offset: const Offset(0, 2)),
                ],
              ),
              child: Column(
                crossAxisAlignment: CrossAxisAlignment.start,
                mainAxisSize: MainAxisSize.min,
                children: [
                  // Nombre dentro del cuadro celeste, con prefijo ERES.
                  Text(
                    'ERES. ' + _label,
                    maxLines: 1,
                    overflow: TextOverflow.ellipsis,
                    style: const TextStyle(
                      fontSize: 24,
                      fontWeight: FontWeight.w900,
                      color: Colors.black,
                    ),
                  ),
                  const SizedBox(height: 8),
                  Text(
                    'Confianza: ${(100 * _confidence).toStringAsFixed(1)}%',
                    style: const TextStyle(fontWeight: FontWeight.w700, color: Colors.black),
                  ),
                  const SizedBox(height: 6),
                  if (_others.isNotEmpty)
                    Wrap(
                      spacing: 10,
                      runSpacing: 4,
                      children: _others
                          .map((e) => Text(
                                '${e.label} ${(e.confidence * 100).toStringAsFixed(0)}%',
                                style: const TextStyle(fontSize: 12, color: Colors.black87),
                              ))
                          .toList(),
                    ),
                  const SizedBox(height: 8),
                  Row(
                    children: [
                      const Spacer(),
                      _lastElapsedMs <= 500
                          ? const Chip(label: Text('OK < 500 ms'))
                          : const Chip(label: Text('Lento > 500 ms'), backgroundColor: Colors.orangeAccent),
                    ],
                  ),
                ],
              ),
            ),
          ),

          // Métricas en la esquina inferior derecha
          Positioned(
            right: 16,
            bottom: 16,
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.end,
              children: [
                const Text('Tiempo', style: TextStyle(color: Colors.white)),
                Text('$_lastElapsedMs ms', style: const TextStyle(fontWeight: FontWeight.w700, color: Colors.white)),
                const SizedBox(height: 6),
                _lastElapsedMs <= 500
                    ? const Chip(label: Text('OK < 500 ms'))
                    : const Chip(label: Text('Lento > 500 ms'), backgroundColor: Colors.orangeAccent),
              ],
            ),
          ),
        ],
      ),
    );
  }
}

extension on Size {
  double get area => width * height;
}
