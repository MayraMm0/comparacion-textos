# Divide una letra en frases (una por línea)
def segmentar(letra):
    # split("\n") separa por saltos de línea.
    # El filtro 'if linea.strip()' descarta líneas vacías o de puros espacios,
    return [linea for linea in letra.split("\n") if linea.strip()]

