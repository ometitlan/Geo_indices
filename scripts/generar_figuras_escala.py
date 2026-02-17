# Genera figuras de comparacion de escalas NLCD vs NAIP vs DINOv2
# Salida: E:\Resultados\escala_*.png

import numpy as np
import rasterio
from rasterio.windows import Window
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import Rectangle
from PIL import Image

NLCD_PATH = r'E:\nuevaszonasusa\nlcd_nola.tif'
NAIP_PATHS = [
    r'E:\nuevaszonasusa\naip_nola-0000000000-0000032768-016.tif',
    r'E:\nuevaszonasusa\naip_nola-0000032768-0000032768.tif',
    r'E:\nuevaszonasusa\naip_nola-0000000000-0000000000-017.tif',
    r'E:\nuevaszonasusa\naip_nola-0000032768-0000000000.tif',
]

CLASS_NAMES = ['Vegetacion', 'Suelo', 'Agua', 'Urbano']
CLASS_COLORS = ['#228B22', '#8B4513', '#1E90FF', '#808080']
CLASS_CMAP = np.array([[34,139,34], [139,69,19], [30,144,255], [128,128,128]], dtype=np.uint8)
OUT = r'E:\Resultados'


def colorear_nlcd(nlcd):
    h, w = nlcd.shape
    rgb = np.zeros((h, w, 3), dtype=np.uint8)
    for c in range(4):
        rgb[nlcd == c] = CLASS_CMAP[c]
    return rgb


def main():
    # Cargar NLCD
    with rasterio.open(NLCD_PATH) as src:
        nlcd_full = src.read(1)
        nlcd_transform = src.transform
        print(f'NLCD: {nlcd_full.shape}, res={src.res}')

    # Abrir tiles NAIP
    naip_tiles = []
    for p in NAIP_PATHS:
        try:
            t = rasterio.open(p)
            sample = t.read(window=Window(t.width//2, t.height//2, 10, 10))
            if sample.max() > 0:
                naip_tiles.append(t)
                print(f'NAIP tile: {t.width}x{t.height}')
        except Exception:
            pass
    print(f'Tiles validos: {len(naip_tiles)}')

    # Buscar zona diversa
    best_entropy = 0
    best_pos = (nlcd_full.shape[0]//2, nlcd_full.shape[1]//2)
    for r in range(10, nlcd_full.shape[0] - 40, 4):
        for c in range(10, nlcd_full.shape[1] - 40, 4):
            block = nlcd_full[r:r+32, c:c+32]
            props = np.array([(block == i).mean() for i in range(4)])
            ps = props[props > 0]
            ent = -(ps * np.log(ps + 1e-10)).sum()
            if ent > best_entropy:
                best_entropy = ent
                best_pos = (r, c)

    roi_r, roi_c = best_pos
    center_nlcd_r = roi_r + 16
    center_nlcd_c = roi_c + 16
    x_geo = nlcd_transform.c + center_nlcd_c * nlcd_transform.a + center_nlcd_r * nlcd_transform.b
    y_geo = nlcd_transform.f + center_nlcd_c * nlcd_transform.d + center_nlcd_r * nlcd_transform.e
    print(f'Zona diversa: ({roi_r},{roi_c}), geo=({x_geo:.0f},{y_geo:.0f})')

    # Buscar tile NAIP
    naip_tile = None
    for t in naip_tiles:
        b = t.bounds
        if b.left <= x_geo <= b.right and b.bottom <= y_geo <= b.top:
            naip_tile = t
            break
    if naip_tile is None:
        t = naip_tiles[0]
        b = t.bounds
        x_geo = (b.left + b.right) / 2
        y_geo = (b.bottom + b.top) / 2
        naip_tile = t
        inv_t = ~nlcd_transform
        col_n, row_n = inv_t * (x_geo, y_geo)
        roi_r = int(row_n) - 16
        roi_c = int(col_n) - 16
        center_nlcd_r = roi_r + 16
        center_nlcd_c = roi_c + 16
        print('Redirigido al centro del tile NAIP')

    # Leer NAIP 960x960
    naip_row, naip_col = naip_tile.index(x_geo, y_geo)
    NAIP_VIEW = 960
    half_view = NAIP_VIEW // 2
    r0 = max(0, naip_row - half_view)
    c0 = max(0, naip_col - half_view)
    naip_big = naip_tile.read(window=Window(c0, r0, NAIP_VIEW, NAIP_VIEW))
    naip_rgb = np.moveaxis(naip_big[:3], 0, -1)
    center = NAIP_VIEW // 2
    print(f'NAIP vista: {naip_big.shape}')

    # ================================================================
    # FIGURA 1: Tres componentes lado a lado
    # ================================================================
    print('\nGenerando Fig 1...')
    nlcd_view = nlcd_full[roi_r:roi_r+32, roi_c:roi_c+32]
    fig, axes = plt.subplots(1, 3, figsize=(20, 7))

    ax = axes[0]
    ax.imshow(colorear_nlcd(nlcd_view), interpolation='nearest',
              extent=[0, 32*30, 32*30, 0])
    for i in range(0, 32*30+1, 16*30):
        ax.axhline(i, color='red', lw=2, ls='--', alpha=0.8)
        ax.axvline(i, color='red', lw=2, ls='--', alpha=0.8)
    for i in range(0, 32*30+1, 8*30):
        ax.axhline(i, color='yellow', lw=1, ls=':', alpha=0.6)
        ax.axvline(i, color='yellow', lw=1, ls=':', alpha=0.6)
    ax.set_title('NLCD (30m/px)\nRojo: bloque actual 16x16 (480m)\n'
                 'Amarillo: propuesto 8x8 (240m)',
                 fontsize=11, fontweight='bold')
    ax.set_xlabel('metros')
    ax.set_ylabel('metros')
    handles = [mpatches.Patch(color=c, label=n)
               for n, c in zip(CLASS_NAMES, CLASS_COLORS)]
    ax.legend(handles=handles, loc='lower right', fontsize=8)

    ax = axes[1]
    ax.imshow(naip_rgb, extent=[0, NAIP_VIEW, NAIP_VIEW, 0])
    ax.add_patch(Rectangle((center-240, center-240), 480, 480,
                            lw=3, edgecolor='red', facecolor='none', ls='--',
                            label='NLCD 16x16 = 480m'))
    ax.add_patch(Rectangle((center-16, center-16), 32, 32,
                            lw=3, edgecolor='lime', facecolor='none',
                            label='NAIP actual 32x32 = 32m'))
    ax.add_patch(Rectangle((center-112, center-112), 224, 224,
                            lw=3, edgecolor='yellow', facecolor='none', ls=':',
                            label='NAIP propuesto 224x224 = 224m'))
    ax.set_title('NAIP RGB (1m/px)\nMisma zona geografica',
                 fontsize=11, fontweight='bold')
    ax.set_xlabel('metros')
    ax.legend(loc='lower right', fontsize=8)

    ax = axes[2]
    patch_32 = naip_rgb[center-16:center+16, center-16:center+16]
    upscaled = np.array(Image.fromarray(patch_32).resize((224, 224), Image.BILINEAR))
    ax.imshow(upscaled)
    ax.set_title('Lo que DINOv2 ve AHORA\n32x32 (32m) upscaled a 224x224\n'
                 '7x zoom artificial',
                 fontsize=11, fontweight='bold', color='red')
    ax.set_xlabel('224 x 224 pixeles (input DINOv2)')

    plt.suptitle('PROBLEMA DE ESCALA: Los tres componentes NO embonan',
                 fontsize=15, fontweight='bold', color='red', y=1.02)
    plt.tight_layout()
    plt.savefig(f'{OUT}/escala_01_tres_componentes.png', dpi=150, bbox_inches='tight')
    plt.close()
    print('  Fig 1 OK')

    # ================================================================
    # FIGURA 2: Parches NAIP 32 vs 224
    # ================================================================
    print('Generando Fig 2...')
    fig, axes = plt.subplots(1, 4, figsize=(22, 5))

    axes[0].imshow(patch_32)
    axes[0].set_title('NAIP actual\n32x32 px = 32m x 32m',
                      fontsize=11, fontweight='bold')
    axes[0].set_xlabel(f'{32*32:,} pixeles')

    axes[1].imshow(upscaled)
    axes[1].set_title('Upscale a DINOv2\n32m interpolado a 224px\n'
                      'INFO INVENTADA',
                      fontsize=11, fontweight='bold', color='red')
    axes[1].set_xlabel('7x zoom artificial')

    patch_224 = naip_rgb[center-112:center+112, center-112:center+112]
    axes[2].imshow(patch_224)
    axes[2].set_title('NAIP propuesto\n224x224 px = 224m x 224m\n'
                      'ENTRA DIRECTO a DINOv2',
                      fontsize=11, fontweight='bold', color='green')
    axes[2].set_xlabel(f'{224*224:,} pixeles REALES')

    half8 = 4
    block_8 = nlcd_full[center_nlcd_r-half8:center_nlcd_r+half8,
                         center_nlcd_c-half8:center_nlcd_c+half8]
    axes[3].imshow(colorear_nlcd(block_8), interpolation='nearest')
    props_8 = np.array([(block_8 == i).sum() / max(block_8.size,1) for i in range(4)])
    s = props_8.sum()
    if s > 0:
        props_8 = props_8 / s
    ptxt = ', '.join([f'{n[0]}={p*100:.0f}%' for n, p in zip(CLASS_NAMES, props_8)])
    axes[3].set_title(f'NLCD propuesto\n8x8 px = 240m x 240m\n{ptxt}',
                      fontsize=10, fontweight='bold', color='green')
    handles = [mpatches.Patch(color=c, label=n) for n, c in zip(CLASS_NAMES, CLASS_COLORS)]
    axes[3].legend(handles=handles, fontsize=7, loc='lower right')

    plt.suptitle('ACTUAL (32m input, 480m label) vs PROPUESTO (224m input, 240m label)',
                 fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(f'{OUT}/escala_02_parches_comparacion.png', dpi=150, bbox_inches='tight')
    plt.close()
    print('  Fig 2 OK')

    # ================================================================
    # FIGURA 3: Areas a escala + tabla
    # ================================================================
    print('Generando Fig 3...')
    fig, axes = plt.subplots(1, 2, figsize=(18, 7))

    ax = axes[0]
    ax.imshow(naip_rgb, extent=[0, NAIP_VIEW, NAIP_VIEW, 0], alpha=0.5)
    ax.add_patch(Rectangle((center-240, center-240), 480, 480,
                            lw=3, edgecolor='red', facecolor='red', alpha=0.15,
                            label='NLCD 16x16 = 480m (etiquetas)'))
    ax.add_patch(Rectangle((center-16, center-16), 32, 32,
                            lw=3, edgecolor='lime', facecolor='lime', alpha=0.5,
                            label='NAIP 32x32 = 32m (input actual)'))
    ax.add_patch(Rectangle((center-112, center-112), 224, 224,
                            lw=3, edgecolor='yellow', facecolor='yellow', alpha=0.15,
                            ls='--', label='NAIP 224x224 = 224m (propuesto)'))
    ax.add_patch(Rectangle((center-120, center-120), 240, 240,
                            lw=2, edgecolor='cyan', facecolor='none', ls=':',
                            label='NLCD 8x8 = 240m (propuesto)'))
    ax.set_xlim(center-300, center+300)
    ax.set_ylim(center+300, center-300)
    ax.set_title('Comparacion de areas (mismo centro)',
                 fontsize=13, fontweight='bold')
    ax.legend(loc='upper left', fontsize=9)
    ax.set_xlabel('metros')
    ax.set_ylabel('metros')

    ax = axes[1]
    ax.axis('off')
    table_data = [
        ['', 'ACTUAL', 'PROPUESTO'],
        ['NLCD (ref)', '16x16 = 256px', '8x8 = 64px'],
        ['NLCD area', '480m x 480m', '240m x 240m'],
        ['NAIP (input)', '32x32 = 1,024px', '224x224 = 50,176px'],
        ['NAIP area', '32m x 32m', '224m x 224m'],
        ['DINOv2 input', '32->224 (7x upscale)', '224 directo (1:1)'],
        ['Cobertura', '0.4% del NLCD', '87% del NLCD'],
        ['Info real', '1,024 px reales', '50,176 px reales'],
        ['Ratio info', '1x', '49x mas'],
    ]
    table = ax.table(cellText=table_data, loc='center', cellLoc='center',
                     colWidths=[0.3, 0.35, 0.35])
    table.auto_set_font_size(False)
    table.set_fontsize(11)
    table.scale(1, 2.2)
    for j in range(3):
        table[0, j].set_facecolor('#333333')
        table[0, j].set_text_props(color='white', fontweight='bold')
    for i in range(1, len(table_data)):
        table[i, 1].set_facecolor('#ffe0e0')
        table[i, 2].set_facecolor('#e0ffe0')
    ax.set_title('Tabla comparativa', fontsize=13, fontweight='bold')

    plt.tight_layout()
    plt.savefig(f'{OUT}/escala_03_areas_tabla.png', dpi=150, bbox_inches='tight')
    plt.close()
    print('  Fig 3 OK')

    # ================================================================
    # FIGURA 4: Proporciones por tamano de bloque
    # ================================================================
    print('Generando Fig 4...')
    block_configs = [
        ('1x1\n(30m)', 1),
        ('4x4\n(120m)', 4),
        ('8x8\n(240m)\nPROPUESTO', 8),
        ('16x16\n(480m)\nACTUAL', 16),
        ('32x32\n(960m)', 32),
    ]

    fig, axes = plt.subplots(2, 5, figsize=(20, 8),
                             gridspec_kw={'height_ratios': [2, 1]})
    for idx, (label, bs) in enumerate(block_configs):
        half = bs // 2
        r0b = max(0, center_nlcd_r - half)
        c0b = max(0, center_nlcd_c - half)
        block = nlcd_full[r0b:r0b+bs, c0b:c0b+bs]

        ax = axes[0, idx]
        ax.imshow(colorear_nlcd(block), interpolation='nearest')
        ax.set_title(f'{label}\n{bs*30}m x {bs*30}m\n{bs*bs} px NLCD',
                     fontsize=9, fontweight='bold')
        ax.set_xticks([])
        ax.set_yticks([])

        props = np.array([(block == i).sum() / max(block.size, 1) for i in range(4)])
        s = props.sum()
        if s > 0:
            props = props / s

        ax = axes[1, idx]
        bars = ax.bar(range(4), props, color=CLASS_COLORS,
                      edgecolor='black', lw=0.5)
        ax.set_ylim(0, 1.15)
        ax.set_xticks(range(4))
        ax.set_xticklabels(['V', 'S', 'A', 'U'], fontsize=10)
        for bar, val in zip(bars, props):
            if val > 0.02:
                ax.text(bar.get_x() + bar.get_width()/2,
                        bar.get_height() + 0.02,
                        f'{val*100:.0f}%', ha='center', fontsize=8,
                        fontweight='bold')

    plt.suptitle('Proporciones segun tamano de bloque NLCD (mismo centro)',
                 fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(f'{OUT}/escala_04_proporciones_por_bloque.png',
                dpi=150, bbox_inches='tight')
    plt.close()
    print('  Fig 4 OK')

    # ================================================================
    # FIGURA 5: Diagrama resumen actual vs propuesto
    # ================================================================
    print('Generando Fig 5...')
    fig = plt.figure(figsize=(20, 8))

    ax1 = fig.add_subplot(1, 2, 1)
    ax1.set_xlim(0, 500)
    ax1.set_ylim(0, 500)
    ax1.set_aspect('equal')
    ax1.add_patch(Rectangle((10, 10), 480, 480, lw=3, edgecolor='red',
                             facecolor='#ffe0e0', alpha=0.3))
    ax1.text(250, 480, 'NLCD 16x16\n480m x 480m\n256 px referencia',
             ha='center', va='top', fontsize=12, fontweight='bold', color='red')
    ax1.add_patch(Rectangle((234, 234), 32, 32, lw=3, edgecolor='lime',
                             facecolor='lime', alpha=0.6))
    ax1.annotate('NAIP 32x32\n32m x 32m\n= 0.4% del NLCD!',
                 xy=(250, 250), xytext=(380, 100),
                 fontsize=11, fontweight='bold', color='green',
                 arrowprops=dict(arrowstyle='->', color='green', lw=2))
    ax1.text(250, 40, 'DINOv2: 32px -> 224px (7x upscale artificial)',
             ha='center', fontsize=10, color='purple', style='italic')
    ax1.set_title('CONFIGURACION ACTUAL', fontsize=16,
                  fontweight='bold', color='red')
    ax1.set_xlabel('metros')
    ax1.set_ylabel('metros')

    ax2 = fig.add_subplot(1, 2, 2)
    ax2.set_xlim(0, 500)
    ax2.set_ylim(0, 500)
    ax2.set_aspect('equal')
    off = 130
    ax2.add_patch(Rectangle((off, off), 240, 240, lw=3, edgecolor='green',
                             facecolor='#e0ffe0', alpha=0.3))
    ax2.text(off+120, off+235, 'NLCD 8x8 = 240m\n64 px referencia',
             ha='center', va='top', fontsize=12, fontweight='bold',
             color='darkgreen')
    ax2.add_patch(Rectangle((off+8, off+8), 224, 224, lw=3, edgecolor='blue',
                             facecolor='blue', alpha=0.12, ls='--'))
    ax2.text(off+120, off+110,
             'NAIP 224x224\n224m x 224m\n= 87% del NLCD\n\n'
             'Entra DIRECTO\na DINOv2 (1:1)',
             ha='center', va='center', fontsize=11, fontweight='bold',
             color='blue')
    ax2.text(250, 40, 'DINOv2: 224px directo (sin upscale)',
             ha='center', fontsize=10, color='purple', fontweight='bold')
    ax2.set_title('CONFIGURACION PROPUESTA', fontsize=16,
                  fontweight='bold', color='green')
    ax2.set_xlabel('metros')

    plt.suptitle('Las tres piezas deben embonar: NLCD ~ NAIP ~ DINOv2',
                 fontsize=16, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig(f'{OUT}/escala_05_resumen_diagrama.png',
                dpi=150, bbox_inches='tight')
    plt.close()
    print('  Fig 5 OK')

    # Cerrar tiles
    for t in naip_tiles:
        t.close()

    print('\nTodas las figuras en E:\\Resultados\\')


if __name__ == '__main__':
    main()
