"""Genera la memoria técnica en PDF a partir de los resultados (results/summary.csv)."""
from __future__ import annotations

import argparse
import csv
import json
import os

import matplotlib
from reportlab.lib import colors
from reportlab.lib.enums import TA_JUSTIFY
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (Image, KeepTogether, Paragraph, SimpleDocTemplate, Spacer,
                                Table, TableStyle)

FONTS = os.path.join(matplotlib.get_data_path(), "fonts", "ttf")
for name, file in [("Body", "DejaVuSerif"), ("Body-Bold", "DejaVuSerif-Bold"),
                   ("Body-Italic", "DejaVuSerif-Italic"),
                   ("Body-BoldItalic", "DejaVuSerif-BoldItalic"), ("Mono", "DejaVuSansMono")]:
    pdfmetrics.registerFont(TTFont(name, os.path.join(FONTS, file + ".ttf")))
pdfmetrics.registerFontFamily("Body", normal="Body", bold="Body-Bold", italic="Body-Italic",
                              boldItalic="Body-BoldItalic")

TEXT = ParagraphStyle("t", fontName="Body", fontSize=11, leading=14.2, spaceAfter=5,
                      alignment=TA_JUSTIFY)
H1 = ParagraphStyle("h1", parent=TEXT, fontName="Body-Bold", fontSize=13.5, leading=17,
                    spaceBefore=8, spaceAfter=5, keepWithNext=True,
                    textColor=colors.HexColor("#173f73"))
H2 = ParagraphStyle("h2", parent=H1, fontSize=11.5, spaceBefore=4, spaceAfter=3)
BULLET = ParagraphStyle("b", parent=TEXT, leftIndent=14, bulletIndent=3, spaceAfter=2)
FORMULA = ParagraphStyle("f", parent=TEXT, alignment=1, spaceBefore=2, spaceAfter=7)
CAPTION = ParagraphStyle("c", parent=TEXT, fontSize=11, leading=13, alignment=1,
                         fontName="Body-Italic", spaceAfter=8)
CELL = ParagraphStyle("cell", fontName="Body", fontSize=11, leading=13, alignment=1)
NAMES = {"bb": "B&amp;B", "geo": "Geométrica", "sa": "SA", "nsga2": "NSGA-II"}

p = lambda s: Paragraph(s, TEXT)
h1 = lambda s: Paragraph(s, H1)
h2 = lambda s: Paragraph(s, H2)
f = lambda s: Paragraph(s, FORMULA)


def bullets(items):
    return [Paragraph(i, BULLET, bulletText="•") for i in items]


def table(data, widths):
    t = Table([[Paragraph(str(c), CELL) for c in row] for row in data], colWidths=widths,
              repeatRows=1)
    t.setStyle(TableStyle([("LINEABOVE", (0, 0), (-1, 0), 1, colors.black),
                           ("LINEBELOW", (0, 0), (-1, 0), 0.6, colors.black),
                           ("LINEBELOW", (0, -1), (-1, -1), 1, colors.black),
                           ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e8eef7")),
                           ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                           ("TOPPADDING", (0, 0), (-1, -1), 1.5),
                           ("BOTTOMPADDING", (0, 0), (-1, -1), 2.5)]))
    return t


def figure(path, width, caption):
    img = Image(path)
    ratio = img.imageHeight / img.imageWidth
    img.drawWidth, img.drawHeight = width, width * ratio
    return KeepTogether([img, Paragraph(caption, CAPTION)])


def pair(a, b, caption, width=8.4 * cm):
    cells = []
    for path in (a, b):
        img = Image(path)
        img.drawHeight = width * img.imageHeight / img.imageWidth
        img.drawWidth = width
        cells.append(img)
    return KeepTogether([Table([cells], colWidths=[width + 0.2 * cm] * 2),
                         Paragraph(caption, CAPTION)])


def build(name: str, date: str, repo: str, out: str) -> None:
    with open("results/summary.csv") as fh:
        rows = list(csv.DictReader(fh))
    with open("results/raw.json") as fh:
        raw = json.load(fh)
    get = {(int(r["n"]), r["algo"]): r for r in rows}

    def num(x, d=2):
        return f"{float(x):.{d}f}".replace(".", ",")

    story = [
        Paragraph("Planificación multiobjetivo de rutas de drones en entornos urbanos",
                  ParagraphStyle("title", parent=H1, fontSize=17, leading=21, spaceBefore=0)),
        p(f"<b>Actividad 2</b><br/><b>Estudiante:</b> {name}<br/><b>Fecha de entrega:</b> {date}"
          f"<br/><b>Repositorio:</b> {repo}"),

        h1("1. Introducción"),
        p("Un dron parte de un hub, debe visitar N destinos y regresar, evitando zonas de "
          "vuelo prohibido (<i>no-fly</i>) y recargando cuando la batería no alcanza. Se "
          "quieren minimizar a la vez la distancia, el riesgo acumulado sobre zonas "
          "sensibles y el número de recargas. Estos objetivos entran en conflicto, por lo "
          "que no existe en general una única ruta óptima sino una <b>frontera de Pareto</b>. "
          "El problema generaliza el del viajante (TSP), que es NP-difícil."),
        p("Se comparan tres enfoques: un Branch-and-Bound (B&amp;B) con vuelta atrás, una "
          "heurística geométrica basada en visibilidad, y dos metaheurísticas (simulated "
          "annealing, SA, y NSGA-II). Todos los algoritmos, la geometría y las métricas "
          "están implementados en Python sin librerías de optimización; NumPy y Matplotlib "
          "se usan solo para métricas y gráficas."),

        h1("2. Modelado formal"),
        h2("2.1. Grafo y variables"),
        p("Sea G = (V, A) un grafo dirigido con V = {0} ∪ D ∪ S: el hub 0, los destinos D "
          "(|D| = N) y las estaciones de recarga S. Cada arco a ∈ A es un camino libre de "
          "obstáculos con un peso vectorial w(a) = ⟨d(a), r(a), b(a)⟩. Entre dos nodos puede "
          "haber varios arcos alternativos (más cortos o más seguros), así que G es un "
          "multigrafo."),
        p("Una solución es (π, α): una permutación π de D y, para cada uno de los N+1 tramos "
          "consecutivos del circuito 0, π<sub>1</sub>, …, π<sub>N</sub>, 0, una opción "
          "α<sub>t</sub>: un arco directo (κ = 0) o un desvío por una estación s ∈ S "
          "(κ = 1). El objetivo es"),
        f("min F(π, α) = ( Σ<sub>t</sub> d(α<sub>t</sub>),&#160; Σ<sub>t</sub> r(α<sub>t</sub>),"
          "&#160; Σ<sub>t</sub> κ(α<sub>t</sub>) )"),
        p("sujeto a que cada destino aparezca exactamente una vez, a que ningún arco corte "
          "una zona no-fly y a que la batería consumida desde la última recarga, "
          "u<sub>t</sub>, no supere la capacidad B. Con un desvío se exige "
          "u<sub>t−1</sub> + b<sub>1</sub> ≤ B y b<sub>2</sub> ≤ B, y queda "
          "u<sub>t</sub> = b<sub>2</sub>; sin él, u<sub>t</sub> = u<sub>t−1</sub> + b ≤ B. "
          "Una solución x domina a y si F(x) ≤ F(y) componente a componente y F(x) ≠ F(y)."),
        p("<b>Interpretación adoptada:</b> la condición «visitar una sola vez» se aplica a "
          "los destinos. Las estaciones son nodos opcionales y reutilizables, de modo que el "
          "circuito es hamiltoniano sobre {0} ∪ D. Se admite como máximo una recarga por "
          "tramo y la recarga es siempre completa."),
        h2("2.2. Geometría, riesgo y batería"),
        p("Las zonas no-fly son polígonos convexos. Un segmento pq está bloqueado si corta "
          "alguna arista (test de orientación mediante productos vectoriales, incluidos los "
          "casos colineales) o si su punto medio es interior (algoritmo del rayo). Las cajas "
          "envolventes descartan pronto la mayoría de comprobaciones."),
        p("El <b>grafo de visibilidad</b> contiene los nodos de V, los vértices de cada "
          "polígono desplazados 80 m hacia fuera y puntos en anillo alrededor de las zonas "
          "sensibles; hay arista entre dos puntos si se ven. La densidad de riesgo es "
          "ρ(x) = 0,02 + Σ<sub>z</sub> ω<sub>z</sub> exp(−‖x − c<sub>z</sub>‖² / "
          "2σ<sub>z</sub>²) y el riesgo de un segmento es su integral, aproximada por la "
          "regla del punto medio con paso de 100 m."),
        p("El consumo es direccional: b = d·(1 − v·û), con v el viento relativo (‖v‖ = 0,2) "
          "y û el sentido de vuelo. Por eso b(i, j) ≠ b(j, i). Los arcos de cada par se "
          "obtienen con Dijkstra minimizando d + λr para λ ∈ {0, 1, 6}, descartando los "
          "dominados. La frontera que se calcula es la de este modelo discretizado, no la "
          "del espacio continuo."),

        h1("3. Descripción de algoritmos"),
        h2("3.1. Evaluación de un circuito (común)"),
        p("Fijada π, elegir caminos y recargas es un camino mínimo multiobjetivo con "
          "recursos. Se resuelve por programación dinámica con etiquetas (d, r, k, u): en "
          "cada tramo se combinan las etiquetas con las opciones factibles y se eliminan las "
          "dominadas en las cuatro componentes. La batería u forma parte de la dominancia "
          "porque una etiqueta más larga pero con más carga puede acabar siendo mejor. Las "
          "heurísticas limitan a 10 las etiquetas por tramo durante la búsqueda y, al final, "
          "reevalúan con hasta 60 los circuitos del archivo (fase de refinado)."),
        p("Las soluciones no dominadas se guardan en un archivo con una «escalera» 2D "
          "(distancia creciente, riesgo decreciente) por cada número de recargas; comprobar "
          "dominancia cuesta O(K log m) por búsqueda binaria."),
        h2("3.2. Branch-and-Bound (exact_bb/)"),
        p("Recorre en profundidad el árbol de permutaciones, propagando las etiquetas del "
          "prefijo y visitando primero los hijos más prometedores. Para cada etiqueta se "
          "calcula una cota inferior de lo que falta: cada nodo pendiente necesita un arco "
          "de salida y otro de entrada, de modo que la suma de los mínimos admisibles "
          "(la mayor de ambas sumas) nunca sobreestima d, r ni b. La cota de recargas es"),
        f("k<sub>min</sub> = k + max(0, ⌈(u + b<sub>LB</sub> − B) / B⌉)"),
        p("Se poda la etiqueta si el archivo ya contiene una solución que domina su cota "
          "relajada por (1+ε), con ε = 0,01; la dominancia entre etiquetas reparte otro ε "
          "entre los niveles. Si la búsqueda <b>termina</b>, la frontera cubre toda solución "
          "del modelo con un factor de aproximadamente (1+ε)² en distancia y riesgo, sin "
          "empeorar las recargas. Es por tanto exacto salvo esa tolerancia. Con límite de "
          "tiempo (60 s) se comporta como algoritmo <i>anytime</i> y pierde la garantía. El "
          "archivo se inicializa con un único circuito de vecino más cercano. El peor caso "
          "sigue siendo O(N!)."),
        h2("3.3. Heurística geométrica (geo_heuristic/)"),
        p("Sobre los caminos de visibilidad se define, para cinco pesos w ∈ [0, 1], un coste "
          "escalar c<sub>ij</sub> = mín (1−w)·d/d̄ + w·r/r̄. Se construyen circuitos por "
          "vecino más cercano y por barrido angular alrededor del hub, se mejoran con 2-opt "
          "(invertir un subcamino) y Or-opt (mover bloques de 1 a 3 destinos) y se evalúan "
          "en ambos sentidos. Es determinista. Cada pasada de búsqueda local examina O(N²) "
          "vecinos con coste O(N) cada uno."),
        h2("3.4. Metaheurísticas (metaheuristic/)"),
        p("<b>Simulated annealing.</b> <i>Refina</i> las soluciones geométricas: una cadena "
          "por cada uno de 8 pesos w, iniciada en el circuito de vecino más cercano mejorado "
          "por búsqueda local. La energía es la mejor etiqueta según "
          "(1−w)·d/d<sub>0</sub> + w·r/r<sub>0</sub> + γk, alternando γ ∈ {0,01; 0,08}. Los "
          "vecinos se generan con 2-opt, Or-opt e intercambio; un empeoramiento Δ se acepta "
          "con probabilidad exp(−Δ/T), con enfriamiento geométrico de T = 0,02 a 0,001. "
          "Toda etiqueta evaluada alimenta el archivo."),
        p("<b>NSGA-II.</b> Cada individuo es (π, w). Usa ordenación no dominada rápida, "
          "distancia de <i>crowding</i>, torneo binario, cruce OX (probabilidad 0,9), "
          "mutación (0,8) y supervivencia elitista (μ+λ) con población 60. Seis individuos "
          "se inicializan con vecino más cercano y el resto al azar. SA y NSGA-II disponen "
          "del mismo presupuesto: 9 600 evaluaciones."),

        h1("4. Setup experimental"),
        p("Cuatro ciudades sintéticas de 10×10 km, generadas con semilla fija y guardadas en "
          "JSON, con 6 estaciones, 5 zonas sensibles y B = 18:"),
        table([["Instancia", "N", "Polígonos no-fly", "Semilla"],
               ["city_n10", 10, 3, 101], ["city_n15", 15, 4, 102],
               ["city_n20", 20, 4, 103], ["city_n25", 25, 5, 104]],
              [4 * cm, 2 * cm, 4.5 * cm, 3 * cm]),
        Spacer(1, 6),
        p(f"Cada algoritmo se ejecuta cinco veces por instancia (semillas 0–4 en los "
          f"aleatorizados) en Python {raw['python']}, sobre un contenedor Linux con 2 núcleos "
          f"y 8 GB de RAM, en un solo proceso. La memoria pico se mide con "
          f"<font name='Mono'>tracemalloc</font> en una ejecución aparte, para no distorsionar "
          f"los tiempos; incluye solo lo que reserva el solver. La construcción del grafo, "
          f"común a todos, tarda entre {num(min(raw['graph_time'].values()))} y "
          f"{num(max(raw['graph_time'].values()))} s y se excluye."),
        p("Para cada instancia, los tres objetivos se normalizan con el mínimo y máximo de la "
          "unión de todas las fronteras; el conjunto no dominado de esa unión es la "
          "<b>frontera de referencia</b>. Métricas:"),
        *bullets([
            "<b>Hipervolumen (HV):</b> volumen 3D dominado respecto al punto (1,1; 1,1; 1,1), "
            "dividido por 1,1³. Mayor es mejor.",
            "<b>Diversidad:</b> distancia euclídea media entre pares de soluciones. Mide "
            "dispersión, no calidad.",
            "<b>IGD+:</b> distancia media desde la referencia hasta la frontera obtenida, "
            "contando solo lo que falta por mejorar. Menor es mejor.",
            "<b>Robustez:</b> desviación típica entre las cinco réplicas."]),

        h1("5. Resultados"),
    ]
    data = [["N", "Algoritmo", "Tiempo (s)", "Mem. (MB)", "Sol.", "HV ± σ", "Divers.", "IGD+"]]
    for n in (10, 15, 20, 25):
        for a in NAMES:
            r = get[n, a]
            mark = "*" if a == "bb" and int(r["complete"]) == 0 else ""
            data.append([n, NAMES[a], num(r["time"]) + mark, num(r["peak_mb"]),
                         num(r["size"], 1), f"{num(r['hv'], 3)} ± {num(r['hv_std'], 3)}",
                         num(r["div"]), num(r["igd"], 3)])
    story += [
        table(data, [1 * cm, 3 * cm, 2.2 * cm, 1.8 * cm, 1.4 * cm, 3.6 * cm, 2.1 * cm, 1.9 * cm]),
        Paragraph("Tabla 1. Medias de cinco réplicas. * Cortado por el límite de 60 s.", CAPTION),
        pair("results/tiempo.png", "results/memoria.png",
             "Figura 1. Tiempo medio y memoria pico frente a N (escala logarítmica)."),
        pair("results/hipervolumen.png", "results/diversidad.png",
             "Figura 2. Hipervolumen y diversidad de la frontera (barras: desviación típica)."),
        figure("results/fronteras.png", 16 * cm,
               "Figura 3. Fronteras aproximadas (semilla 0): color = algoritmo, símbolo = "
               "número de recargas."),
        figure("results/rutas.png", 16 * cm,
               "Figura 4. Extremos de la frontera de SA en N = 20. En negro, zonas no-fly; en "
               "rojo, densidad de riesgo; triángulos, estaciones."),

        h1("6. Discusión"),
        h2("6.1. Coste computacional"),
        p("El B&amp;B solo completa la búsqueda en N = 10 (unos 15 s y 44 525 nodos). Desde "
          "N = 15 agota los 60 s: el número de permutaciones pasa de 3,6·10<super>6</super> a "
          "1,3·10<super>12</super> y la cota de arcos mínimos, admisible pero débil, no "
          "compensa ese crecimiento. Además, con tres objetivos la poda es menos eficaz que "
          "en un TSP clásico, porque una rama solo se descarta si <i>todas</i> sus etiquetas "
          "están dominadas. La heurística geométrica es la más rápida, por debajo de 0,25 s "
          "en todos los casos. SA y NSGA-II tardan entre 5 y 11 s; como su presupuesto de "
          "evaluaciones es fijo, el tiempo crece poco con N. La memoria del solver es "
          "modesta: el DFS solo conserva la rama actual y el archivo."),
        h2("6.2. Calidad de la frontera"),
        p(f"En N = 10 el B&amp;B completo obtiene el mayor HV ({num(get[10,'bb']['hv'],3)}), "
          f"pero la heurística geométrica queda muy cerca ({num(get[10,'geo']['hv'],3)}) en "
          f"una fracción del tiempo. En N = 15 las heurísticas superan ligeramente al B&amp;B "
          f"cortado y encuentran una ruta más corta (38,9 frente a 39,4 km). En N = 20 gana "
          f"la geométrica en HV ({num(get[20,'geo']['hv'],3)}). En N = 25 el B&amp;B se "
          f"hunde ({num(get[25,'bb']['hv'],3)}): el DFS apenas sale de los primeros "
          f"subárboles y ninguna de sus soluciones llega a la referencia, mientras que SA y "
          f"NSGA-II rondan {num(get[25,'sa']['hv'],2)}. Que el B&amp;B devuelva muchas "
          f"soluciones allí (43) no implica calidad."),
        p("La diversidad debe leerse junto al HV: un conjunto pequeño de puntos muy "
          "separados puntúa alto sin cubrir bien la frontera. Los valores no son "
          "comparables entre instancias, porque la normalización es propia de cada una."),
        h2("6.3. Robustez estocástica"),
        p(f"En N = 10 y 15 SA y NSGA-II tienen σ(HV) nula al redondear a tres decimales."
          f" En N = 20 aparece la variabilidad: σ(HV) = "
          f"{num(get[20,'sa']['hv_std'],3)} en SA y {num(get[20,'nsga2']['hv_std'],3)} en "
          f"NSGA-II, y ambos quedan por debajo de la geométrica. Es un resultado relevante: "
          f"más cómputo aleatorio no garantiza mejorar una construcción determinista. SA "
          f"parte de soluciones ya optimizadas, lo que probablemente explica que resista mejor que NSGA-II, cuya "
          f"población casi aleatoria necesitaría más generaciones o una búsqueda local "
          f"(algoritmo memético). La geométrica usa además un barrido angular y ambos "
          f"sentidos de recorrido, que SA no incorpora como arranque."),
        h2("6.4. Trade-offs de las rutas"),
        p("La Figura 4 ilustra el conflicto: la ruta de mínimo riesgo rodea las zonas "
          "sensibles a costa de más kilómetros y, según la instancia, de alguna recarga "
          "adicional. El decisor puede elegir un punto intermedio de la frontera según la "
          "normativa o la urgencia de la entrega."),
        h2("6.5. Limitaciones"),
        *bullets([
            "Instancias sintéticas, una por tamaño: las diferencias entre valores de N "
            "mezclan el efecto del tamaño con el de la geometría.",
            "Tres caminos alternativos por par y una recarga por tramo como máximo.",
            "No se modelan peso de carga, tiempo de recarga, altura ni obstáculos móviles.",
            "Los ajustes de SA y NSGA-II no se han optimizado sistemáticamente.",
            "La referencia es la unión de resultados, no la frontera real para N ≥ 15."]),

        h1("7. Conclusiones"),
        p("Separar el problema en geometría (caminos factibles), secuencia (permutación) y "
          "decisiones de recurso (etiquetas) permite que los cuatro algoritmos compartan "
          "modelo y se comparen en igualdad de condiciones. El B&amp;B es la opción adecuada "
          "para instancias pequeñas o cuando se necesita una garantía; la heurística "
          "geométrica ofrece la mejor relación calidad/tiempo y es apropiada para "
          "replanificar en línea; SA y NSGA-II son útiles para refinar y enriquecer la "
          "frontera cuando hay varios segundos disponibles."),
        p("Como mejoras: cotas basadas en árboles de expansión o relajación de asignación "
          "para el B&amp;B, inicializar NSGA-II con la heurística geométrica y añadirle "
          "búsqueda local, e incorporar un índice espacial para mapas con muchos obstáculos."),
        h2("Referencias"),
        *bullets([
            "Deb, K. et al. (2002). A fast and elitist multiobjective genetic algorithm: "
            "NSGA-II. <i>IEEE Trans. Evolutionary Computation</i>, 6(2), 182–197.",
            "Kirkpatrick, S., Gelatt, C. D. y Vecchi, M. P. (1983). Optimization by simulated "
            "annealing. <i>Science</i>, 220, 671–680.",
            "Lozano-Pérez, T. y Wesley, M. A. (1979). An algorithm for planning collision-free "
            "paths among polyhedral obstacles. <i>Comm. ACM</i>, 22(10), 560–570.",
            "Ishibuchi, H. et al. (2015). Modified distance calculation in generational "
            "distance and inverted generational distance. <i>EMO 2015</i>, LNCS 9019."]),
    ]

    def footer(canvas, doc):
        canvas.setFont("Body", 11)
        canvas.drawCentredString(A4[0] / 2, 1.1 * cm, str(doc.page))

    doc = SimpleDocTemplate(out, pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm,
                            topMargin=1.7 * cm, bottomMargin=1.8 * cm,
                            title="Planificación multiobjetivo de rutas de drones", author=name)
    doc.build(story, onFirstPage=footer, onLaterPages=footer)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--nombre", default="")
    ap.add_argument("--fecha", default="")
    ap.add_argument("--repo", default="")
    ap.add_argument("--out", default="docs/memoria.pdf")
    a = ap.parse_args()
    build(a.nombre or "[Nombre y apellidos]", a.fecha or "[dd/mm/aaaa]",
          a.repo or "[enlace a GitHub/GitLab]", a.out)
