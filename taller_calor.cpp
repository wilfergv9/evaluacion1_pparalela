/**
 * Taller 3 — Simulación de difusión de calor en una placa 2D
 * Curso: Programación Paralela
 *
 * INSTRUCCIONES:
 *   Complete las secciones marcadas con "// TODO:" siguiendo las indicaciones
 *   del enunciado del taller. No modifique las funciones de inicialización,
 *   exportación ni verificación.
 *
 * COMPILACIÓN:
 *   g++ -std=c++17 -O2 -fopenmp taller_calor.cpp -o taller_calor.o -lm
 *
 * EJECUCIÓN:
 *   ./taller3 [tamaño_grilla] [iteraciones]
 *   Ejemplo: ./taller3 512 1000
 *
 * VISUALIZACIÓN (Python/matplotlib):
 *   python3 visualizar_calor.py placa_final.csv
 */

#include <iostream>
#include <vector>
#include <cmath>
#include <chrono>
#include <fstream>
#include <iomanip>
#include <omp.h>

// ============================================================
// Alias: la grilla es un vector 1D accedido como 2D
// Usamos arreglo 1D para mejor localidad de caché.
// Acceso: grilla[i * N + j] equivale a grilla[i][j]
// ============================================================
using Grilla = std::vector<double>;

// ============================================================
// Inicializa la placa con condiciones de frontera fijas:
//   - Borde superior:  100.0 °C
//   - Borde inferior:    0.0 °C
//   - Borde izquierdo:   0.0 °C
//   - Borde derecho:     0.0 °C
//   - Interior:          0.0 °C (estado inicial)
// ============================================================
Grilla inicializar_placa(int N) {
    Grilla g(N * N, 0.0);

    // Borde superior (fila 0) = 100 °C
    for (int j = 0; j < N; ++j) {
        g[0 * N + j] = 100.0;
    }

    // Los demás bordes ya son 0.0 por inicialización
    return g;
}

// ============================================================
// Exporta la grilla a un archivo CSV para visualización
// ============================================================
void exportar_csv(const Grilla& g, int N, const std::string& archivo) {
    std::ofstream out(archivo);
    out << std::fixed << std::setprecision(4);
    for (int i = 0; i < N; ++i) {
        for (int j = 0; j < N; ++j) {
            if (j > 0) out << ",";
            out << g[i * N + j];
        }
        out << "\n";
    }
    out.close();
    std::cout << "  Exportado a: " << archivo << std::endl;
}

// ============================================================
// Calcula la diferencia máxima entre dos grillas (convergencia)
// ============================================================
double diferencia_maxima(const Grilla& a, const Grilla& b, int N) {
    double max_diff = 0.0;
    for (int i = 1; i < N - 1; ++i) {
        for (int j = 1; j < N - 1; ++j) {
            double diff = std::abs(a[i * N + j] - b[i * N + j]);
            if (diff > max_diff) max_diff = diff;
        }
    }
    return max_diff;
}

// ============================================================
// PARTE A: Simulación secuencial (doble buffer)
//
// En cada iteración, la temperatura de cada celda interior
// se actualiza como el promedio de sus 4 vecinas:
//
//   T_nueva[i][j] = 0.25 * (T[i-1][j] + T[i+1][j] +
//                            T[i][j-1] + T[i][j+1])
//
// Se usan dos grillas (doble buffer): se lee de una y se
// escribe en la otra, luego se intercambian.
// ============================================================
double simular_secuencial(int N, int iteraciones, Grilla& placa_final) {
    Grilla actual = inicializar_placa(N);
    Grilla nueva  = inicializar_placa(N);

    auto inicio = std::chrono::high_resolution_clock::now();

    for (int iter = 0; iter < iteraciones; ++iter) {
        // Actualizar celdas interiores (filas 1..N-2, columnas 1..N-2)
        for (int i = 1; i < N - 1; ++i) {
            for (int j = 1; j < N - 1; ++j) {
                nueva[i * N + j] = 0.25 * (
                    actual[(i - 1) * N + j] +
                    actual[(i + 1) * N + j] +
                    actual[i * N + (j - 1)] +
                    actual[i * N + (j + 1)]
                );
            }
        }
        // Intercambiar grillas
        std::swap(actual, nueva);
    }

    auto fin = std::chrono::high_resolution_clock::now();
    placa_final = actual;
    return std::chrono::duration<double>(fin - inicio).count();
}

// ============================================================
// PARTE B: Simulación paralela con OpenMP (parallel for)
// ============================================================
double simular_paralela(int N, int iteraciones, Grilla& placa_final, int num_hilos) {
    Grilla actual = inicializar_placa(N);
    Grilla nueva  = inicializar_placa(N);

    auto inicio = std::chrono::high_resolution_clock::now();

    for (int iter = 0; iter < iteraciones; ++iter) {
        // TODO: Paralelice el doble bucle sobre celdas interiores.
        //       Use #pragma omp parallel for con num_threads(num_hilos).
        //       Considere:
        //         - ¿Es seguro paralelizar el bucle sobre i? ¿Por qué?
        //         - ¿Hay dependencias entre iteraciones del bucle externo?
        //         - ¿Qué schedule sería apropiado?
        //         - ¿Necesita cláusula collapse(2)? ¿Qué diferencia haría?
        #pragma omp parallel for num_threads(num_hilos) schedule(static)

        for (int i = 1; i < N - 1; ++i) {
            for (int j = 1; j < N - 1; ++j) {
                nueva[i * N + j] = 0.25 * (
                    actual[(i - 1) * N + j] +
                    actual[(i + 1) * N + j] +
                    actual[i * N + (j - 1)] +
                    actual[i * N + (j + 1)]
                );
            }
        }
        std::swap(actual, nueva);
    }

    auto fin = std::chrono::high_resolution_clock::now();
    placa_final = actual;
    return std::chrono::duration<double>(fin - inicio).count();
}

// ============================================================
// PARTE C: Simulación paralela con criterio de convergencia
//
// En lugar de un número fijo de iteraciones, la simulación
// se detiene cuando la diferencia máxima entre dos pasos
// consecutivos es menor que un umbral (epsilon).
// ============================================================
double simular_convergencia(int N, double epsilon, int max_iter,
                            Grilla& placa_final, int num_hilos,
                            int& iteraciones_reales) {
    Grilla actual = inicializar_placa(N);
    Grilla nueva  = inicializar_placa(N);

    auto inicio = std::chrono::high_resolution_clock::now();

    iteraciones_reales = 0;
    for (int iter = 0; iter < max_iter; ++iter) {
        double max_diff = 0.0;

        // TODO: Paralelice este bucle y calcule max_diff en paralelo.
        //       Use reduction(max:max_diff) para encontrar la diferencia
        //       máxima de forma segura entre hilos.
        #pragma omp parallel for num_threads(num_hilos) schedule(static) \
        reduction(max:max_diff)
        for (int i = 1; i < N - 1; ++i) {
            for (int j = 1; j < N - 1; ++j) {
                nueva[i * N + j] = 0.25 * (
                    actual[(i - 1) * N + j] +
                    actual[(i + 1) * N + j] +
                    actual[i * N + (j - 1)] +
                    actual[i * N + (j + 1)]
                );
                double diff = std::abs(nueva[i * N + j] - actual[i * N + j]);
                if (diff > max_diff) max_diff = diff;
            }
        }

        std::swap(actual, nueva);
        iteraciones_reales = iter + 1;

        if (max_diff < epsilon) {
            break;
        }
    }

    auto fin = std::chrono::high_resolution_clock::now();
    placa_final = actual;
    return std::chrono::duration<double>(fin - inicio).count();
}

// ============================================================
// Función principal
// ============================================================
int main(int argc, char* argv[]) {
    int N = 256;
    int iteraciones = 1000;
    if (argc > 1) N = std::atoi(argv[1]);
    if (argc > 2) iteraciones = std::atoi(argv[2]);

    std::cout << "=================================================" << std::endl;
    std::cout << " Taller 3: Difusión de calor 2D con OpenMP"        << std::endl;
    std::cout << "=================================================" << std::endl;
    std::cout << "Grilla: " << N << "×" << N << std::endl;
    std::cout << "Iteraciones: " << iteraciones << std::endl;
    std::cout << "Procesadores disponibles: " << omp_get_max_threads() << std::endl;
    std::cout << std::endl;

    Grilla placa_seq, placa_par;

    // --- Versión secuencial ---
    double t_seq = simular_secuencial(N, iteraciones, placa_seq);
    std::cout << "--- Secuencial ---" << std::endl;
    std::cout << "  Tiempo: " << std::fixed << std::setprecision(4) << t_seq << " s" << std::endl;
    exportar_csv(placa_seq, N, "placa_secuencial.csv");
    std::cout << std::endl;

    // --- Versiones paralelas con distintos hilos ---
    std::vector<int> hilos_prueba = {1, 2, 4, 8};

    std::cout << "=== Tabla de rendimiento (iteraciones fijas) ===" << std::endl;
    std::cout << std::left << std::setw(8) << "Hilos"
              << std::setw(14) << "Tiempo(s)"
              << std::setw(12) << "Speedup"
              << std::setw(12) << "Eficiencia" << std::endl;
    std::cout << std::string(46, '-') << std::endl;

    for (int nh : hilos_prueba) {
        double t = simular_paralela(N, iteraciones, placa_par, nh);
        double su = t_seq / t;
        double ef = su / nh;
        std::cout << std::setw(8) << nh
                  << std::setw(14) << t
                  << std::setw(12) << su
                  << std::setw(12) << ef << std::endl;

        // Verificar corrección
        double err = diferencia_maxima(placa_seq, placa_par, N);
        if (err > 1e-10) {
            std::cout << "  [ADVERTENCIA] Diferencia vs. secuencial: " << err << std::endl;
        }
    }
    std::cout << std::endl;

    // --- Exportar resultado paralelo (4 hilos) para visualización ---
    simular_paralela(N, iteraciones, placa_par, 4);
    exportar_csv(placa_par, N, "placa_paralela.csv");

    // --- Parte C: Convergencia ---
    std::cout << "=== Convergencia (epsilon = 1e-4) ===" << std::endl;
    double epsilon = 1e-4;
    int max_iter = 100000;

    for (int nh : {1, 4}) {
        int iters_reales;
        Grilla placa_conv;
        double t = simular_convergencia(N, epsilon, max_iter, placa_conv, nh, iters_reales);
        std::cout << "  " << nh << " hilo(s): " << iters_reales << " iteraciones, "
                  << t << " s" << std::endl;
    }

    // --- Experimento con distintos tamaños de grilla ---
    std::cout << "\n=== Escalabilidad (4 hilos, " << iteraciones << " iter) ===" << std::endl;
    std::cout << std::setw(10) << "Grilla"
              << std::setw(14) << "Seq(s)"
              << std::setw(14) << "Par(s)"
              << std::setw(12) << "Speedup" << std::endl;
    std::cout << std::string(50, '-') << std::endl;

    for (int sz : {128, 256, 512, 1024}) {
        Grilla ps, pp;
        double ts = simular_secuencial(sz, iteraciones, ps);
        double tp = simular_paralela(sz, iteraciones, pp, 4);
        std::cout << std::setw(6) << sz << "×" << std::setw(3) << sz
                  << std::setw(14) << ts
                  << std::setw(14) << tp
                  << std::setw(12) << ts / tp << std::endl;
    }

    std::cout << "\n--- Fin del taller ---" << std::endl;
    return 0;
}
