# Prueba visual de empalme 100%: NLCD 7x7 (210m) vs NAIP 210x210 (210m)
# LCM(14, 30) = 210 -> cobertura exacta 100%
# Salida: E:\Resultados\empalme210_*.png

import numpy as np
import rasterio
from rasterio.windows import Window
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import Rectangle
from PIL import Image
from pathlib import Path

NLCD_PATH = r'E:\nuevaszonasusa\nlcd_nola.tif'
NAIP_PATHS = [
    r'E:\nuevaszonasusa\naip_nola-0000000000-0000032768-016.tif',
    r'E:\nuevaszonasusa\naip_nola-0000032768-0000032768.tif',
    r'E:\nuevaszonasusa\naip_nola-0000000000-0000000000-017.tif',
    r'E:\nuevaszonasusa\naip_nola-0000032768-0000000000.tif',
]

OUT = Path(r'E:\Resultados')
BLOCK_SIZE = 7      # NLCD pixels (7 x 30m = 210m)
PATCH_SIZE = 210    # NAIP pixels (210 x 1m = 210m)
# 210 = LCM(14, 30) -> NAIP y NLCD cubren EXACTAMENTE la misma area
# 210 = 15 x 14 -> multiplo exacto del patch size de DINOv2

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


def leer_parche_naip(tile, x_geo, y_geo, size):
    row, col = tile.index(x_geo, y_geo)
    half = size // 2
    r0 = row - half
    c0 = col - half
    if r0 < 0 or c0 < 0 or r0 + size > tile.height or c0 + size > tile.width:
        return None
    patch = tile.read(window=Window(c0, r0, size, size))
    if patch.max() == 0 or (patch.sum(axis=0) > 0).mean() < 0.5:
        return None
    return patch


def main():
    print("=" * 60)
    print("  PRUEBA DE EMPALME 100%")
    print(f"  NLCD:  {BLOCK_SIZE}x{BLOCK_SIZE} px @ 30m = {BLOCK_SIZE*30}m")
    print(f"  NAIP:  {PATCH_SIZE}x{PATCH_SIZE} px @ 1m  = {PATCH_SIZE}m")
    print(f"  Cobertura: {PATCH_SIZE}/{BLOCK_SIZE*30}*100 = {PATCH_SIZE/(BLOCK_SIZE*30)*100:.1f}%")
    print(f"  DINOv2: {PATCH_SIZE} -> 224 (upscale {224/PATCH_SIZE:.2f}x)")
    print(f"  210 = 15 x 14 (multiplo exacto de patch DINOv2)")
    print("=" * 60)

    with rasterio.open(NLCD_PATH) as src:
        nlcd = src.read(1)
        nlcd_tf = src.transform
        print(f"\nNLCD: {nlcd.shape}")

    tiles = []
    for p in NAIP_PATHS:
        try:
            t = rasterio.open(p)
            s = t.read(window=Window(t.width//2, t.height//2, 10, 10))
            if s.max() > 0:
                tiles.append(t)
        except Exception:
            pass
    print(f"NAIP tiles: {len(tiles)}")

    # Buscar bloques diversos, con agua, con urbano, con vegetacion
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
            ps = props[props > 0]
            ent = -(ps * np.log(ps + 1e-10)).sum()

            cr = r0 + BLOCK_SIZE // 2
            cc = c0 + BLOCK_SIZE // 2
            x = nlcd_tf.c + cc * nlcd_tf.a + cr * nlcd_tf.b
            y = nlcd_tf.f + cc * nlcd_tf.d + cr * nlcd_tf.e
            candidatos.append((ent, bi, bj, r0, c0, props, x, y))

    candidatos.sort(key=lambda x: -x[0])
    print(f"Bloques 7x7 validos: {len(candidatos)}")

    # Seleccionar 12 ejemplos variados
    seleccionados = []
    usados = set()

    categorias = [
        ('Diverso', lambda c: -c[0]),              # mayor entropia
        ('Agua', lambda c: -c[5][2]),               # mayor agua
        ('Urbano', lambda c: -c[5][3]),             # mayor urbano
        ('Vegetacion', lambda c: -c[5][0]),         # mayor vegetacion
    ]

    for cat_name, sort_fn in categorias:
        sorted_c = sorted(candidatos, key=sort_fn)
        count = 0
        for c in sorted_c:
            if count >= 3:
                break
            if (c[1], c[2]) in usados:
                continue
            tile = encontrar_tile(tiles, c[6], c[7])
            if tile is None:
                continue
            patch = leer_parche_naip(tile, c[6], c[7], PATCH_SIZE)
            if patch is None:
                continue
            seleccionados.append((cat_name, c, patch))
            usados.add((c[1], c[2]))
            count += 1

    print(f"Seleccionados: {len(seleccionados)}")

    # ================================================================
    # FIGURA 1: Overlay NLCD sobre NAIP (12 ejemplos)
    # ================================================================
    n_sel = len(seleccionados)
    n_cols_fig = 4
    n_rows_fig = (n_sel + n_cols_fig - 1) // n_cols_fig

    fig, axes = plt.subplots(n_rows_fig, n_cols_fig, figsize=(24, n_rows_fig * 6))
    axes = axes.ravel()

    for i, (tipo, cand, naip_patch) in enumerate(seleccionados):
        ent, bi, bj, r0, c0, props, x_geo, y_geo = cand
        ax = axes[i]

        naip_rgb = np.moveaxis(naip_patch[:3], 0, -1)
        ax.imshow(naip_rgb, extent=[0, PATCH_SIZE, PATCH_SIZE, 0])

        # Superponer NLCD pixeles
        # NAIP 210m = NLCD 210m -> escala 1:1 en metros -> 1 px NLCD = 30 px NAIP
        block = nlcd[r0:r0+BLOCK_SIZE, c0:c0+BLOCK_SIZE]
        for pr in range(BLOCK_SIZE):
            for pc in range(BLOCK_SIZE):
                clase = block[pr, pc]
                color = CLASS_COLORS[clase]
                x0 = pc * 30  # 30 px NAIP por px NLCD
                y0 = pr * 30
                rect = plt.Rectangle((x0, y0), 30, 30,
                                     facecolor=color, alpha=0.35,
                                     edgecolor='white', lw=0.5)
                ax.add_patch(rect)

        props_txt = ' '.join([f'{n[0]}:{p*100:.0f}%' for n, p in zip(CLASS_NAMES, props)])
        ax.set_title(f'{tipo} - {props_txt}', fontsize=9, fontweight='bold')
        ax.set_xlim(0, PATCH_SIZE)
        ax.set_ylim(PATCH_SIZE, 0)

    # Ocultar axes vacios
    for j in range(n_sel, len(axes)):
        axes[j].set_visible(False)

    handles = [mpatches.Patch(color=c, alpha=0.5, label=n)
               for n, c in zip(CLASS_NAMES, CLASS_COLORS)]
    fig.legend(handles=handles, loc='lower center', ncol=4, fontsize=12)
    plt.suptitle(
        f'EMPALME 100%: NAIP {PATCH_SIZE}x{PATCH_SIZE} ({PATCH_SIZE}m) + '
        f'NLCD {BLOCK_SIZE}x{BLOCK_SIZE} ({BLOCK_SIZE*30}m) = MISMA AREA EXACTA\n'
        f'Cobertura: {PATCH_SIZE/(BLOCK_SIZE*30)*100:.0f}% | '
        f'DINOv2: {PATCH_SIZE}->224 (x{224/PATCH_SIZE:.2f} upscale minimo)',
        fontsize=13, fontweight='bold')
    plt.tight_layout()
    plt.savefig(OUT / 'empalme210_overlay_12ejemplos.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("Fig 1: 12 overlays OK")

    # ================================================================
    # FIGURA 2: Comparacion 3 configs en el mismo punto
    # ================================================================
    tipo, cand, naip_210 = seleccionados[0]
    ent, bi, bj, r0, c0, props_7, x_geo, y_geo = cand
    naip_rgb_210 = np.moveaxis(naip_210[:3], 0, -1)

    # Tambien leer NAIP grande para extraer 224x224
    tile = encontrar_tile(tiles, x_geo, y_geo)
    naip_224_raw = leer_parche_naip(tile, x_geo, y_geo, 224)
    naip_rgb_224 = np.moveaxis(naip_224_raw[:3], 0, -1) if naip_224_raw is not None else naip_rgb_210

    fig, axes = plt.subplots(3, 4, figsize=(24, 16))

    # --- Fila 1: ACTUAL (32x32 NAIP, 16x16 NLCD) ---
    cr = r0 + BLOCK_SIZE // 2
    cc = c0 + BLOCK_SIZE // 2
    r0_16 = max(0, cr - 8)
    c0_16 = max(0, cc - 8)
    block_16 = nlcd[r0_16:r0_16+16, c0_16:c0_16+16]
    props_16 = np.array([(block_16 == c).sum() / max(block_16.size, 1) for c in range(4)])
    if props_16.sum() > 0: props_16 /= props_16.sum()

    axes[0, 0].imshow(colorear_nlcd(block_16), interpolation='nearest')
    axes[0, 0].set_title('NLCD 16x16 (480m)', fontsize=11, fontweight='bold', color='red')

    patch_32 = naip_rgb_210[89:121, 89:121]  # centro 32x32
    axes[0, 1].imshow(patch_32)
    axes[0, 1].set_title('NAIP 32x32 (32m)', fontsize=11, fontweight='bold', color='red')

    up_32 = np.array(Image.fromarray(patch_32).resize((224, 224), Image.BILINEAR))
    axes[0, 2].imshow(up_32)
    axes[0, 2].set_title('DINOv2: 32->224\n(7.0x upscale)', fontsize=11, fontweight='bold', color='red')

    bars = axes[0, 3].bar(range(4), props_16, color=CLASS_COLORS, edgecolor='black')
    axes[0, 3].set_ylim(0, 1.1); axes[0, 3].set_xticks(range(4))
    axes[0, 3].set_xticklabels(['V','S','A','U'])
    axes[0, 3].set_title(f'Props 16x16\nCobertura: 0.4%', fontsize=11, fontweight='bold', color='red')
    for bar, val in zip(bars, props_16):
        if val > 0.01:
            axes[0, 3].text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.02,
                            f'{val*100:.0f}%', ha='center', fontsize=10, fontweight='bold')

    # --- Fila 2: PROPUESTA A (224x224 NAIP, 8x8 NLCD) = 87% ---
    r0_8 = max(0, cr - 4)
    c0_8 = max(0, cc - 4)
    block_8 = nlcd[r0_8:r0_8+8, c0_8:c0_8+8]
    props_8 = np.array([(block_8 == c).sum() / max(block_8.size, 1) for c in range(4)])
    if props_8.sum() > 0: props_8 /= props_8.sum()

    axes[1, 0].imshow(colorear_nlcd(block_8), interpolation='nearest')
    axes[1, 0].set_title('NLCD 8x8 (240m)', fontsize=11, fontweight='bold', color='orange')

    axes[1, 1].imshow(naip_rgb_224)
    axes[1, 1].set_title('NAIP 224x224 (224m)', fontsize=11, fontweight='bold', color='orange')

    axes[1, 2].imshow(naip_rgb_224)
    axes[1, 2].set_title('DINOv2: 224 directo\n(1.0x sin upscale)', fontsize=11, fontweight='bold', color='orange')

    bars = axes[1, 3].bar(range(4), props_8, color=CLASS_COLORS, edgecolor='black')
    axes[1, 3].set_ylim(0, 1.1); axes[1, 3].set_xticks(range(4))
    axes[1, 3].set_xticklabels(['V','S','A','U'])
    axes[1, 3].set_title(f'Props 8x8\nCobertura: 87%', fontsize=11, fontweight='bold', color='orange')
    for bar, val in zip(bars, props_8):
        if val > 0.01:
            axes[1, 3].text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.02,
                            f'{val*100:.0f}%', ha='center', fontsize=10, fontweight='bold')

    # --- Fila 3: PROPUESTA B (210x210 NAIP, 7x7 NLCD) = 100% ---
    block_7 = nlcd[r0:r0+7, c0:c0+7]

    axes[2, 0].imshow(colorear_nlcd(block_7), interpolation='nearest')
    axes[2, 0].set_title('NLCD 7x7 (210m)', fontsize=11, fontweight='bold', color='green')

    axes[2, 1].imshow(naip_rgb_210)
    axes[2, 1].set_title('NAIP 210x210 (210m)', fontsize=11, fontweight='bold', color='green')

    up_210 = np.array(Image.fromarray(naip_rgb_210).resize((224, 224), Image.BILINEAR))
    axes[2, 2].imshow(up_210)
    axes[2, 2].set_title('DINOv2: 210->224\n(1.07x upscale minimo)', fontsize=11, fontweight='bold', color='green')

    bars = axes[2, 3].bar(range(4), props_7, color=CLASS_COLORS, edgecolor='black')
    axes[2, 3].set_ylim(0, 1.1); axes[2, 3].set_xticks(range(4))
    axes[2, 3].set_xticklabels(['V','S','A','U'])
    axes[2, 3].set_title(f'Props 7x7\nCobertura: 100%', fontsize=11, fontweight='bold', color='green')
    for bar, val in zip(bars, props_7):
        if val > 0.01:
            axes[2, 3].text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.02,
                            f'{val*100:.0f}%', ha='center', fontsize=10, fontweight='bold')

    # Etiquetas de fila
    for row, (label, color) in enumerate([
        ('ACTUAL\n(0.4% cobertura)', 'red'),
        ('OPCION A: 87%\n(8x8 + 224x224)', 'orange'),
        ('OPCION B: 100%\n(7x7 + 210x210)', 'green')
    ]):
        axes[row, 0].set_ylabel(label, fontsize=12, fontweight='bold', color=color, rotation=0,
                                 labelpad=80, va='center')

    plt.suptitle('MISMO PUNTO: Actual vs Opcion A (87%) vs Opcion B (100%)',
                 fontsize=15, fontweight='bold')
    plt.tight_layout()
    plt.savefig(OUT / 'empalme210_3opciones_comparacion.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("Fig 2: 3 opciones OK")

    # ================================================================
    # FIGURA 3: Tabla resumen
    # ================================================================
    fig, ax = plt.subplots(figsize=(14, 6))
    ax.axis('off')

    table_data = [
        ['', 'ACTUAL', 'OPCION A (87%)', 'OPCION B (100%)'],
        ['NLCD bloque', '16x16 = 256 px', '8x8 = 64 px', '7x7 = 49 px'],
        ['NLCD area', '480m x 480m', '240m x 240m', '210m x 210m'],
        ['NAIP parche', '32x32 = 1,024 px', '224x224 = 50,176 px', '210x210 = 44,100 px'],
        ['NAIP area', '32m x 32m', '224m x 224m', '210m x 210m'],
        ['Cobertura NAIP/NLCD', '0.4%', '87%', '100%'],
        ['DINOv2 input', '32->224 (7.0x)', '224 directo (1.0x)', '210->224 (1.07x)'],
        ['DINOv2 patches', '16x16 = 256', '16x16 = 256', '15x15 = 225'],
        ['Info real px', '1,024', '50,176', '44,100'],
        ['Multiplo de 14', 'No (32)', 'Si (224=16x14)', 'Si (210=15x14)'],
        ['NLCD=NAIP area?', 'NO (480 vs 32)', 'NO (240 vs 224)', 'SI (210 = 210)'],
    ]

    table = ax.table(cellText=table_data, loc='center', cellLoc='center',
                     colWidths=[0.22, 0.22, 0.26, 0.30])
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1, 2.0)

    # Header
    for j in range(4):
        table[0, j].set_facecolor('#333333')
        table[0, j].set_text_props(color='white', fontweight='bold')
    # Color columns
    for i in range(1, len(table_data)):
        table[i, 1].set_facecolor('#ffe0e0')  # rojo
        table[i, 2].set_facecolor('#fff3e0')  # naranja
        table[i, 3].set_facecolor('#e0ffe0')  # verde

    # Highlight key row
    for j in [1, 2, 3]:
        table[5, j].set_text_props(fontweight='bold', fontsize=11)
        table[10, j].set_text_props(fontweight='bold', fontsize=11)

    ax.set_title('Comparacion de configuraciones de empalme',
                 fontsize=14, fontweight='bold', pad=20)
    plt.tight_layout()
    plt.savefig(OUT / 'empalme210_tabla_comparacion.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("Fig 3: Tabla OK")

    for t in tiles:
        t.close()

    print(f"\nTodo en {OUT}")


if __name__ == '__main__':
    main()
