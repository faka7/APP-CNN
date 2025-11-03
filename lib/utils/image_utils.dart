import 'dart:typed_data';
import 'dart:ui' as ui;

import 'package:camera/camera.dart';
import 'package:google_mlkit_face_detection/google_mlkit_face_detection.dart';
import 'package:google_mlkit_commons/google_mlkit_commons.dart';

class ImageUtils {
  // Convierte CameraImage YUV a InputImage (para ML Kit)
  static InputImage inputImageFromCameraImage(
      CameraImage image, int rotation, CameraLensDirection lensDirection) {
    final plane = image.planes.first;
    final inputImageData = InputImageMetadata(
      size: ui.Size(image.width.toDouble(), image.height.toDouble()),
      rotation: _rotationFromSensor(rotation),
      format: InputImageFormat.nv21,
      bytesPerRow: plane.bytesPerRow,
    );

    // NV21 esperado por Android/MLKit: compón desde YUV420
    final nv21 = _yuv420ToNv21(image);
    return InputImage.fromBytes(bytes: nv21, metadata: inputImageData);
  }

  static InputImageRotation _rotationFromSensor(int sensorRotation) {
    switch (sensorRotation) {
      case 0:
        return InputImageRotation.rotation0deg;
      case 90:
        return InputImageRotation.rotation90deg;
      case 180:
        return InputImageRotation.rotation180deg;
      case 270:
      default:
        return InputImageRotation.rotation270deg;
    }
  }

  // YUV420 -> NV21
  static Uint8List _yuv420ToNv21(CameraImage image) {
    final width = image.width;
    final height = image.height;
    final ySize = width * height;
    final uvSize = width * height ~/ 2;

  // bytes de planos se acceden a través de yPlane/uPlane/vPlane abajo

    final out = Uint8List(ySize + uvSize);
    // Algunas implementaciones añaden padding por row; copiar fila por fila
    final yPlane = image.planes[0];
    for (int row = 0; row < height; row++) {
      final start = row * yPlane.bytesPerRow;
      out.setRange(row * width, row * width + width, yPlane.bytes.sublist(start, start + width));
    }

    // NV21 es VU intercalado
    int uvIndex = ySize;
    final uPlane = image.planes[1];
    final vPlane = image.planes[2];
    final uvWidth = width ~/ 2;
    final uvHeight = height ~/ 2;
    for (int row = 0; row < uvHeight; row++) {
      for (int col = 0; col < uvWidth; col++) {
        final uVal = uPlane.bytes[row * uPlane.bytesPerRow + col * (uPlane.bytesPerPixel ?? 1)];
        final vVal = vPlane.bytes[row * vPlane.bytesPerRow + col * (vPlane.bytesPerPixel ?? 1)];
        out[uvIndex++] = vVal;
        out[uvIndex++] = uVal;
      }
    }

    return out;
  }

  // Convierte YUV420 a bytes RGB (simple y rápido)
  static Uint8List convertYUV420ToImageRGBBytes(CameraImage image) {
    final width = image.width;
    final height = image.height;
    final yPlane = image.planes[0];
    final uPlane = image.planes[1];
    final vPlane = image.planes[2];
    final uvBytesPerPixel = uPlane.bytesPerPixel ?? 2;

    final out = Uint8List(width * height * 3);

    for (int y = 0; y < height; y++) {
      final yRow = yPlane.bytes.sublist(y * yPlane.bytesPerRow, y * yPlane.bytesPerRow + width);
      for (int x = 0; x < width; x++) {
        final uvIndex = (y ~/ 2) * uPlane.bytesPerRow + (x ~/ 2) * uvBytesPerPixel;
        final yp = yRow[x];
        final up = uPlane.bytes[uvIndex];
        final vp = vPlane.bytes[uvIndex];

        final yf = yp.toDouble();
        final uf = up.toDouble() - 128.0;
        final vf = vp.toDouble() - 128.0;

        double r = yf + 1.370705 * vf;
        double g = yf - 0.698001 * vf - 0.337633 * uf;
        double b = yf + 1.732446 * uf;

        r = r.clamp(0.0, 255.0);
        g = g.clamp(0.0, 255.0);
        b = b.clamp(0.0, 255.0);

        final idx = (y * width + x) * 3;
        out[idx] = r.toInt();
        out[idx + 1] = g.toInt();
        out[idx + 2] = b.toInt();
      }
    }

    return out;
  }

  // Recorta un rect del RGB con consideraciones de rotación y espejo
  static _RgbImage cropRgb({
    required Uint8List rgbBytes,
    required int imageWidth,
    required int imageHeight,
    required ui.Rect rect,
    required int rotation,
    required bool mirror,
  }) {
    // Ajustar rect a coordenadas válidas
  int left = rect.left.floor().clamp(0, imageWidth - 1);
  int top = rect.top.floor().clamp(0, imageHeight - 1);
  int right = rect.right.ceil().clamp(1, imageWidth);
  int bottom = rect.bottom.ceil().clamp(1, imageHeight);

    int w = (right - left).clamp(1, imageWidth);
    int h = (bottom - top).clamp(1, imageHeight);

    // Extraer región (sin rotación/flip por simplicidad, suficientemente preciso con cámara frontal espejo)
    final out = Uint8List(w * h * 3);
    for (int y = 0; y < h; y++) {
      for (int x = 0; x < w; x++) {
        int sx = x + left;
        int sy = y + top;
        if (mirror) {
          sx = imageWidth - 1 - sx;
        }
        final srcIdx = (sy * imageWidth + sx) * 3;
        final dstIdx = (y * w + x) * 3;
        out[dstIdx] = rgbBytes[srcIdx];
        out[dstIdx + 1] = rgbBytes[srcIdx + 1];
        out[dstIdx + 2] = rgbBytes[srcIdx + 2];
      }
    }

    return _RgbImage(out, w, h);
  }

  // Redimensiona de forma rápida por muestreo vecino
  static Uint8List resizeRgb({
    required Uint8List rgbBytes,
    required int srcWidth,
    required int srcHeight,
    required int dstWidth,
    required int dstHeight,
  }) {
    final out = Uint8List(dstWidth * dstHeight * 3);
    for (int y = 0; y < dstHeight; y++) {
      final sy = (y * srcHeight / dstHeight).floor();
      for (int x = 0; x < dstWidth; x++) {
        final sx = (x * srcWidth / dstWidth).floor();
        final srcIdx = (sy * srcWidth + sx) * 3;
        final dstIdx = (y * dstWidth + x) * 3;
        out[dstIdx] = rgbBytes[srcIdx];
        out[dstIdx + 1] = rgbBytes[srcIdx + 1];
        out[dstIdx + 2] = rgbBytes[srcIdx + 2];
      }
    }
    return out;
  }
}

class _RgbImage {
  final Uint8List bytes;
  final int width;
  final int height;
  _RgbImage(this.bytes, this.width, this.height);
}
