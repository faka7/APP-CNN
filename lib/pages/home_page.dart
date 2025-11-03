import 'package:flutter/material.dart';
import 'package:flutter_application_1/pages/recognition_page.dart';

class HomePage extends StatelessWidget {
  const HomePage({super.key});

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      body: Stack(
        fit: StackFit.expand,
        children: [
          // Fondo de pantalla 1
          Image.asset(
            'assets/1.jpg',
            fit: BoxFit.cover,
          ),
          // Botón inferior "Ingresar"
          SafeArea(
            child: Align(
              alignment: Alignment.bottomCenter,
              child: Padding(
                padding: const EdgeInsets.fromLTRB(24, 0, 24, 24),
                child: SizedBox(
                  width: double.infinity,
                  child: ElevatedButton(
                    style: ElevatedButton.styleFrom(
                      padding: const EdgeInsets.symmetric(vertical: 16),
                      backgroundColor: Colors.lime,
                      foregroundColor: Colors.black,
                      textStyle: const TextStyle(fontWeight: FontWeight.w800, letterSpacing: 0.5),
                    ),
                    onPressed: () {
                      Navigator.of(context).push(
                        MaterialPageRoute(builder: (_) => const RecognitionPage()),
                      );
                    },
                    child: const Text('INGRESAR'),
                  ),
                ),
              ),
            ),
          ),
        ],
      ),
    );
  }
}
