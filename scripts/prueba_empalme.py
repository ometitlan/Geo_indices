# Prueba visual de empalme: NLCD 8x8 (240m) vs NAIP 224x224 (224m)
# Muestra lado a lado los dos mapas para verificar que cubren la misma area
# Salida: E:\Resultados\prueba_empalme_*.png

import numpy as np
import rasterio
from rasterio.windows import Window
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from pathlib import Path

# Rutas - New Orleans (region de test)
NLCD_PATH = r'E:\nuevaszonasusa\nlcd_nola.tif'
NAIP_PATHS = [
    r'E:\nuevaszonasusa\naip_nola-0000000000-0000032768-016.tif',
    r'E:\nuevaszonasusa\naip_nola-0000032768-0000032768.tif',
    r'E:\nuevaszonasusa\naip_nola-0000000000-0000000000-017.tif',
    r'E:\nuevaszonasusa\naip_nola-0000032768-0000000000.tif',
]

OUT = Path(r'E:\Resultados')
BLOCK_SIZE = 8      # NLCD pixels (8 x 30m = 240m)
PATCH_SIZE = 224    # NAIP pixels (224 x 1m = 224m)

CLASS_NAMES = ['Vegetacion', 'Suelo', 'Agua', 'Urbano']
CLASS_CMAP = np.array([[34,139,34], [139,69,19], [30,144,255], [128,128,128]], dtype=np.uint8)
CLASS_COLORS = ['#228B22', '#8B4513', '#1E90FF', '#808080']


def colorear_nlcd(nlcd):
    h, w = nlcd.shape
    rgb = np.zeros((h, w, 3), dtype=np.uint8)
    for c in range(4):
        rgb[nlcd == c] = CLASS_CMAP[c]
    return rgb


def encontrar_tile(tiles, x, y):
    for t in tiles:
        b = t.bounds
        if b.left <= x <= b.right and b.bottom <= y <= b.top:
            return t
    return None


def leer_parche_naip(tile, x_geo, y_geo, size=224):
    row, col = tile.index(x_geo, y_geo)
    half = size // 2
    r0 = row - half
    c0 = col - half
    if r0 < 0 or c0 < 0 or r0 + size > tile.height or c0 + size > tile.width:
        return None
    window = Window(c0, r0, size, size)
    patch = tile.read(window=window)
    if patch.max() == 0:
        return None
    if (patch.sum(axis=0) > 0).mean() < 0.5:
        return None
    return patch


def main():
    print("=== PRUEBA VISUAL DE EMPALME ===")
    print(f"NLCD: {BLOCK_SIZE}x{BLOCK_SIZE} px @ 30m = {BLOCK_SIZE*30}m")
    print(f"NAIP: {PATCH_SIZE}x{PATCH_SIZE} px @ 1m  = {PATCH_SIZE}m")
    print(f"DINOv2: {PATCH_SIZE}x{PATCH_SIZE} px directo\n")

    # Cargar NLCD
    with rasterio.open(NLCD_PATH) as src:
        nlcd = src.read(1)
        nlcd_tf = src.transform
        print(f"NLCD shape: {nlcd.shape}")

    # Abrir tiles NAIP
    tiles = []
    for p in NAIP_PATHS:
        try:
            t = rasterio.open(p)
            s = t.read(window=Window(t.width//2, t.height//2, 10, 10))
            if s.max() > 0:
                tiles.append(t)
        except Exception:
            pass
    print(f"NAIP tiles validos: {len(tiles)}")

    # Buscar bloques con diversidad de clases
    n_rows = nlcd.shape[0] // BLOCK_SIZE
    n_cols = nlcd.shape[1] // BLOCK_SIZE

    candidatos = []
    for bi in range(n_rows):
        for bj in range(n_cols):
            r0 = bi * BLOCK_SIZE
            c0 = bj * BLOCK_SIZE
            block = nlcd[r0:r0+BLOCK_SIZE, c0:c0+BLOCK_SIZE]
            if block.shape != (BLOCK_SIZE, BLOCK_SIZE):
                continue
            props = np.array([(block == c).sum() / block.size for c in range(4)])
            s = props.sum()
            if s < 0.5:
                continue
            props = props / s

            # Entropia
            ps = props[props > 0]
            ent = -(ps * np.log(ps + 1e-10)).sum()

            # Centro geo
            cr = r0 + BLOCK_SIZE // 2
            cc = c0 + BLOCK_SIZE // 2
            x = nlcd_tf.c + cc * nlcd_tf.a + cr * nlcd_tf.b
            y = nlcd_tf.f + cc * nlcd_tf.d + cr * nlcd_tf.e

            candidatos.append((ent, bi, bj, r0, c0, props, x, y))

    candidatos.sort(key=lambda x: -x[0])
    print(f"Bloques NLCD 8x8 totales: {len(candidatos)}")

    # Seleccionar 9 bloques: 3 diversos, 3 con agua, 3 con urbano
    seleccionados = []
    usados = set()

    # 3 mas diversos
    for c in candidatos:
        if len(seleccionados) >= 3:
            break
        tile = encontrar_tile(tiles, c[6], c[7])
        if tile is None:
            continue
        patch = leer_parche_naip(tile, c[6], c[7], PATCH_SIZE)
        if patch is None:
            continue
        seleccionados.append(('Diverso', c, patch))
        usados.add((c[1], c[2]))

    # 3 con mas agua
    agua_cands = sorted(candidatos, key=lambda x: -x[5][2])
    for c in agua_cands:
        if len(seleccionados) >= 6:
            break
        if (c[1], c[2]) in usados:
            continue
        tile = encontrar_tile(tiles, c[6], c[7])
        if tile is None:
            continue
        patch = leer_parche_naip(tile, c[6], c[7], PATCH_SIZE)
        if patch is None:
            continue
        seleccionados.append(('Agua', c, patch))
        usados.add((c[1], c[2]))

    # 3 con mas urbano
    urb_cands = sorted(candidatos, key=lambda x: -x[5][3])
    for c in urb_cands:
        if len(seleccionados) >= 9:
            break
        if (c[1], c[2]) in usados:
            continue
        tile = encontrar_tile(tiles, c[6], c[7])
        if tile is None:
            continue
        patch = leer_parche_naip(tile, c[6], c[7], PATCH_SIZE)
        if patch is None:
            continue
        seleccionados.append(('Urbano', c, patch))
        usados.add((c[1], c[2]))

    print(f"Bloques seleccionados: {len(seleccionados)}")

    # ================================================================
    # FIGURA: 9 pares NLCD-NAIP lado a lado
    # ================================================================
    n_sel = len(seleccionados)
    fig, axes = plt.subplots(n_sel, 3, figsize=(18, n_sel * 4))

    for i, (tipo, cand, naip_patch) in enumerate(seleccionados):
        ent, bi, bj, r0, c0, props, x_geo, y_geo = cand

        # Col 1: NLCD bloque 8x8 coloreado
        ax = axes[i, 0]
        block = nlcd[r0:r0+BLOCK_SIZE, c0:c0+BLOCK_SIZE]
        ax.imshow(colorear_nlcd(block), interpolation='nearest')
        props_txt = '  '.join([f'{n[0]}:{p*100:.0f}%' for n, p in zip(CLASS_NAMES, props)])
        ax.set_title(f'NLCD 8x8 (240m)\n{props_txt}', fontsize=9, fontweight='bold')
        ax.set_xlabel(f'{BLOCK_SIZE}x{BLOCK_SIZE} px @ 30m')
        # Grilla por pixel
        for g in range(BLOCK_SIZE + 1):
            ax.axhline(g - 0.5, color='white', lw=0.3, alpha=0.5)
            ax.axvline(g - 0.5, color='white', lw=0.3, alpha=0.5)

        # Col 2: NAIP 224x224 RGB
        ax = axes[i, 1]
        naip_rgb = np.moveaxis(naip_patch[:3], 0, -1)
        ax.imshow(naip_rgb)
        ax.set_title(f'NAIP 224x224 (224m)\nTipo: {tipo}', fontsize=9, fontweight='bold')
        ax.set_xlabel(f'{PATCH_SIZE}x{PATCH_SIZE} px @ 1m = input DINOv2')

        # Col 3: Barras de proporciones + NAIP con overlay de clases
        ax = axes[i, 2]
        bars = ax.bar(range(4), props, color=CLASS_COLORS, edgecolor='black', lw=0.5)
        ax.set_ylim(0, 1.1)
        ax.set_xticks(range(4))
        ax.set_xticklabels(CLASS_NAMES, fontsize=8, rotation=15)
        ax.set_ylabel('Proporcion')
        ax.set_title(f'Proporciones NLCD\nH={ent:.2f}', fontsize=9, fontweight='bold')
        for bar, val in zip(bars, props):
            if val > 0.01:
                ax.text(bar.get_x() + bar.get_width()/2,
                        bar.get_height() + 0.02,
                        f'{val*100:.1f}%', ha='center', fontsize=9, fontweight='bold')

    # Leyenda global
    handles = [mpatches.Patch(color=c, label=n) for n, c in zip(CLASS_NAMES, CLASS_COLORS)]
    fig.legend(handles=handles, loc='lower center', ncol=4, fontsize=11,
               bbox_to_anchor=(0.5, -0.01))

    plt.suptitle(
        f'PRUEBA DE EMPALME: NLCD {BLOCK_SIZE}x{BLOCK_SIZE} ({BLOCK_SIZE*30}m) '
        f'vs NAIP {PATCH_SIZE}x{PATCH_SIZE} ({PATCH_SIZE}m)\n'
        f'Ambos cubren la MISMA area geografica - Esto es lo que entraria a DINOv2 (224x224 directo)',
        fontsize=13, fontweight='bold', y=1.01)
    plt.tight_layout()
    plt.savefig(OUT / 'prueba_empalme_9pares.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("Fig 1: 9 pares guardada")

    # ================================================================
    # FIGURA 2: Zoom en 3 ejemplos con superposicion
    # ================================================================
    fig, axes = plt.subplots(1, 3, figsize=(20, 6))
    for i in range(min(3, n_sel)):
        tipo, cand, naip_patch = seleccionados[i]
        ent, bi, bj, r0, c0, props, x_geo, y_geo = cand

        ax = axes[i]
        naip_rgb = np.moveaxis(naip_patch[:3], 0, -1)
        ax.imshow(naip_rgb, extent=[0, 224, 224, 0])

        # Superponer NLCD como rectangulos semitransparentes
        block = nlcd[r0:r0+BLOCK_SIZE, c0:c0+BLOCK_SIZE]
        # Cada pixel NLCD = 30m, pero NAIP = 224m, NLCD = 240m
        # Escala: 224 px NAIP / 240m real = 0.933 px/m
        # Offset: NAIP 224m centrado en 240m NLCD -> 8m de borde = 7.5 px
        scale = 224 / 240  # px NAIP por metro
        offset = (240 - 224) / 2 * scale  # offset en px NAIP

        for pr in range(BLOCK_SIZE):
            for pc in range(BLOCK_SIZE):
                clase = block[pr, pc]
                color = CLASS_COLORS[clase]
                # Posicion en coordenadas NAIP
                x0 = pc * 30 * scale - offset
                y0 = pr * 30 * scale - offset
                w = 30 * scale
                rect = plt.Rectangle((x0, y0), w, w,
                                     facecolor=color, alpha=0.35,
                                     edgecolor='white', lw=0.3)
                ax.add_patch(rect)

        props_txt = '  '.join([f'{n[0]}:{p*100:.0f}%' for n, p in zip(CLASS_NAMES, props)])
        ax.set_title(f'{tipo} - {props_txt}', fontsize=10, fontweight='bold')
        ax.set_xlabel('224 px NAIP (= input DINOv2)')
        ax.set_xlim(0, 224)
        ax.set_ylim(224, 0)

    handles = [mpatches.Patch(color=c, alpha=0.5, label=n)
               for n, c in zip(CLASS_NAMES, CLASS_COLORS)]
    fig.legend(handles=handles, loc='lower center', ncol=4, fontsize=11)
    plt.suptitle('NAIP 224x224 con NLCD 8x8 superpuesto (misma area)',
                 fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(OUT / 'prueba_empalme_overlay.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("Fig 2: Overlay guardada")

    # ================================================================
    # FIGURA 3: Comparacion viejo vs nuevo en el mismo punto
    # ================================================================
    fig, axes = plt.subplots(2, 4, figsize=(22, 10))

    tipo, cand, naip_224 = seleccionados[0]
    ent, bi, bj, r0, c0, props_8, x_geo, y_geo = cand

    # Fila 1: CONFIGURACION ACTUAL (32x32 NAIP, 16x16 NLCD)
    # NLCD 16x16 centrado en el mismo punto
    cr_nlcd = r0 + BLOCK_SIZE // 2
    cc_nlcd = c0 + BLOCK_SIZE // 2
    r0_16 = max(0, cr_nlcd - 8)
    c0_16 = max(0, cc_nlcd - 8)
    block_16 = nlcd[r0_16:r0_16+16, c0_16:c0_16+16]
    props_16 = np.array([(block_16 == c).sum() / max(block_16.size, 1) for c in range(4)])
    if props_16.sum() > 0:
        props_16 /= props_16.sum()

    ax = axes[0, 0]
    ax.imshow(colorear_nlcd(block_16), interpolation='nearest')
    ax.set_title('ACTUAL: NLCD 16x16\n480m x 480m', fontsize=10, fontweight='bold', color='red')

    # NAIP 32x32 (centro del 224)
    naip_rgb = np.moveaxis(naip_224[:3], 0, -1)
    patch_32 = naip_rgb[96:128, 96:128]  # centro 32x32
    ax = axes[0, 1]
    ax.imshow(patch_32)
    ax.set_title('ACTUAL: NAIP 32x32\n32m x 32m', fontsize=10, fontweight='bold', color='red')

    from PIL import Image
    ax = axes[0, 2]
    up = np.array(Image.fromarray(patch_32).resize((224, 224), Image.BILINEAR))
    ax.imshow(up)
    ax.set_title('ACTUAL: DINOv2 input\n32->224 upscale (7x)', fontsize=10, fontweight='bold', color='red')

    ax = axes[0, 3]
    bars = ax.bar(range(4), props_16, color=CLASS_COLORS, edgecolor='black', lw=0.5)
    ax.set_ylim(0, 1.1)
    ax.set_xticks(range(4))
    ax.set_xticklabels(['V', 'S', 'A', 'U'])
    ax.set_title('ACTUAL: Props 16x16', fontsize=10, fontweight='bold', color='red')
    for bar, val in zip(bars, props_16):
        if val > 0.01:
            ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.02,
                    f'{val*100:.0f}%', ha='center', fontsize=9, fontweight='bold')

    # Fila 2: CONFIGURACION NUEVA (224x224 NAIP, 8x8 NLCD)
    block_8 = nlcd[r0:r0+BLOCK_SIZE, c0:c0+BLOCK_SIZE]

    ax = axes[1, 0]
    ax.imshow(colorear_nlcd(block_8), interpolation='nearest')
    ax.set_title('NUEVO: NLCD 8x8\n240m x 240m', fontsize=10, fontweight='bold', color='green')

    ax = axes[1, 1]
    ax.imshow(naip_rgb)
    ax.set_title('NUEVO: NAIP 224x224\n224m x 224m', fontsize=10, fontweight='bold', color='green')

    ax = axes[1, 2]
    ax.imshow(naip_rgb)
    ax.set_title('NUEVO: DINOv2 input\n224 directo (1:1)', fontsize=10, fontweight='bold', color='green')

    ax = axes[1, 3]
    bars = ax.bar(range(4), props_8, color=CLASS_COLORS, edgecolor='black', lw=0.5)
    ax.set_ylim(0, 1.1)
    ax.set_xticks(range(4))
    ax.set_xticklabels(['V', 'S', 'A', 'U'])
    ax.set_title('NUEVO: Props 8x8', fontsize=10, fontweight='bold', color='green')
    for bar, val in zip(bars, props_8):
        if val > 0.01:
            ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.02,
                    f'{val*100:.0f}%', ha='center', fontsize=9, fontweight='bold')

    plt.suptitle('MISMO PUNTO GEOGRAFICO: Configuracion Actual (rojo) vs Nueva (verde)',
                 fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(OUT / 'prueba_empalme_viejo_vs_nuevo.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("Fig 3: Viejo vs Nuevo guardada")

    # Cerrar
    for t in tiles:
        t.close()

    print(f"\nResultados en {OUT}")
    print("Verifica visualmente que NAIP 224x224 y NLCD 8x8 muestran la MISMA zona.")


if __name__ == '__main__':
    main()
