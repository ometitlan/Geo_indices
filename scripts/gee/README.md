# Google Earth Engine

Scripts para exportar datos piloto de E0.

## E2 Expansion V2

La expansion nueva ya no se edita a mano dentro del JavaScript. Las regiones
viven en:

```text
configs/e2/e2_expansion_regions_v2.json
```

Genera el script de Earth Engine con:

```bash
python scripts/e2/generate_gee_e2_expansion_export.py
```

Archivo generado:

```text
scripts/gee/e2_export_expansion_regions.js
```

Uso:

1. Abrir <https://code.earthengine.google.com/>.
2. Pegar `scripts/gee/e2_export_expansion_regions.js`.
3. Cambiar `ACTIVE_BATCH` entre `expansion_v2_01` y `expansion_v2_04`.
4. Ejecutar `Run`.
5. En `Tasks`, lanzar las exportaciones.
6. Descargar los GeoTIFFs desde Drive.
7. Organizar localmente:

```bash
python scripts/e0/organize_gee_e0_exports.py --source ~/Downloads
```

Por defecto exporta:

```javascript
var EXPORT_NAIP = true;
var EXPORT_NLCD4 = false;
var EXPORT_NLCD_RAW = true;
```

Para E2 esto es suficiente:

```text
data/raw/e0/<region>/naip.tif
data/raw/e0/<region>/nlcd_raw.tif
```

`nlcd.tif` es opcional y solo sirve como vista rapida colapsada a cuatro
clases. Las taxonomias reales de E2 se construyen localmente desde
`nlcd_raw.tif`.

La tanda `e2_expansion_regions_v2` quedo en 47 AOIs completos despues de
descartar una region de agua que fallo al exportar NAIP.

## E2 Expansion V3 Screening

V3 no empieza exportando imagenes. Primero genera una tabla CSV de candidatas
con proporciones NLCD:

```bash
python scripts/e2/generate_gee_e2_expansion_screening.py
```

Archivo generado:

```text
scripts/gee/e2_screen_expansion_v3_candidates.js
```

Uso:

1. Pegar `scripts/gee/e2_screen_expansion_v3_candidates.js` en GEE.
2. Ejecutar `Run`.
3. En `Tasks`, exportar el CSV.
4. Descargar el CSV desde Drive.
5. Seleccionar candidatas localmente:

```bash
python scripts/e2/select_e2_expansion_candidates.py --csv <ruta_csv>
```

Despues se genera el exportador real de NAIP + NLCD raw:

```bash
python scripts/e2/generate_gee_e2_expansion_export.py \
  --config configs/e2/e2_expansion_regions_v3_selected.json \
  --output scripts/gee/e2_export_expansion_regions_v3.js
```

## E0

Archivo:

- `e0_export_naip_nlcd.js`

Uso:

1. Abrir <https://code.earthengine.google.com/>.
2. Pegar `e0_export_naip_nlcd.js`.
3. Ejecutar `Run`.
4. En `Tasks`, correr las exportaciones.
5. Descargar los `.tif` desde Google Drive.
6. Organizar localmente:

```bash
python scripts/e0/organize_gee_e0_exports.py --source ~/Downloads
```

El notebook espera:

```text
data/raw/e0/<region>/naip.tif
data/raw/e0/<region>/nlcd.tif
data/raw/e0/<region>/nlcd_raw.tif
```

`nlcd.tif` conserva el colapso E1 de cuatro clases. `nlcd_raw.tif` conserva
los codigos NLCD originales y es el archivo importante para E2/multiclase.
Con `EXPORT_NLCD_RAW = true`, cada region crea tres tareas: NAIP, NLCD 4 clases
y NLCD crudo.

El script usa lotes de exportacion. Cambia esta linea para elegir que tanda
crear en Earth Engine:

```javascript
var ACTIVE_BATCH = 'expansion_balanced_04';
```

Lotes disponibles:

- `core_01`: primeras regiones de inspeccion.
- `soil_01`: regiones candidatas para NLCD 31 (`Barren Land`).
- `water_01`: regiones dominadas por agua o bordes agua/tierra.
- `expansion_balanced_01` a `expansion_balanced_04`: expansiones
  balanceadas con mas vegetacion, urbano, suelo y agua en regiones nuevas.
- `soil_retry_01`: tanda corta de reemplazo para suelo si alguna AOI no tiene
  NAIP o NLCD no la clasifica como `Barren Land`.

El primer empalme ya fue validado con `san_joaquin`. El primer lote usado fue:

- `san_joaquin`: agricultura + borde urbano.
- `phoenix`: urbano + suelo desnudo/desierto.
- `nola`: urbano + agua/humedales.

El lote `soil_01` busca `soil` real segun NLCD 31 (`Barren Land`):

- `soil_white_sands_nm`
- `soil_bonneville_ut`
- `soil_imperial_dunes_ca`
- `soil_black_rock_nv`
- `soil_morenci_mine_az`

Nota: muchas zonas deserticas son NLCD 52 (`Shrub/Scrub`) y en E1 se colapsan
a `vegetation`, no a `soil`. Por eso los candidatos apuntan a dunas, playas,
salares y minas donde NLCD deberia tener mas clase 31.

El lote `water_01` busca mas chips de agua:

- `water_salton_sea_ca`
- `water_lake_mead_nv`
- `water_great_salt_lake_ut`
- `water_okeechobee_fl`
- `water_lake_erie_oh`

Los lotes activos recomendados ahora son `expansion_balanced_01` a
`expansion_balanced_04`. En conjunto agregan 64 AOIs nuevos, 16 por clase
dominante esperada. Se corren por tandas de 16 regiones para no saturar Tasks
ni Drive.

`expansion_balanced_01`:

- Vegetacion: `vegetation_iowa_cropland`, `vegetation_mississippi_forest`,
  `vegetation_willamette_orchard`, `vegetation_everglades_wetland`.
- Urbano: `urban_los_angeles_ca`, `urban_chicago_il`, `urban_houston_tx`,
  `urban_manhattan_ny`.
- Suelo: `soil_death_valley_ca`, `soil_bingham_mine_ut`,
  `soil_hibbing_mine_mn`, `soil_lunar_crater_nv`.
- Agua: `water_chesapeake_md`, `water_sacramento_delta_ca`,
  `water_columbia_river_wa`, `water_florida_keys_fl`.

`expansion_balanced_02`:

- Vegetacion: `vegetation_nebraska_pivot`,
  `vegetation_arkansas_delta_cropland`, `vegetation_maine_forest`,
  `vegetation_california_vineyards`.
- Urbano: `urban_seattle_wa`, `urban_denver_co`, `urban_atlanta_ga`,
  `urban_miami_fl`.
- Suelo: `soil_mojave_dry_lake_ca`, `soil_yucca_flat_nv`,
  `soil_grants_mine_nm`, `soil_powder_river_mine_wy`.
- Agua: `water_mississippi_river_la`, `water_detroit_river_mi`,
  `water_puget_sound_wa`, `water_lake_tahoe_ca`.

`expansion_balanced_03`:

- Vegetacion: `vegetation_kansas_cropland`, `vegetation_vermont_forest`,
  `vegetation_georgia_forest`, `vegetation_yakima_orchard`.
- Urbano: `urban_philadelphia_pa`, `urban_dallas_tx`,
  `urban_las_vegas_nv`, `urban_minneapolis_mn`.
- Suelo: `soil_san_rafael_desert_ut`, `soil_red_desert_wy`,
  `soil_yuma_desert_az`, `soil_soda_lake_ca`.
- Agua: `water_hudson_river_ny`, `water_missouri_river_mo`,
  `water_lake_michigan_wi`, `water_cape_cod_ma`.

`expansion_balanced_04`:

- Vegetacion: `vegetation_north_dakota_cropland`,
  `vegetation_louisiana_wetland`, `vegetation_oregon_forest`,
  `vegetation_central_valley_orchard`.
- Urbano: `urban_san_francisco_ca`, `urban_boston_ma`,
  `urban_newark_nj`, `urban_salt_lake_city_ut`.
- Suelo: `soil_alvord_desert_or`, `soil_trona_pinnacles_ca`,
  `soil_sierrita_mine_az`, `soil_carrizo_plain_ca`.
- Agua: `water_colorado_river_az`, `water_rio_grande_tx`,
  `water_lake_pontchartrain_la`, `water_outer_banks_nc`.

`soil_retry_01`:

- Suelo: `soil_st_anthony_dunes_id`, `soil_great_sand_dunes_co`,
  `soil_coral_pink_dunes_ut`, `soil_kennecott_tailings_ut`.

Despues de organizar los GeoTIFFs, reconstruye el manifest E1 y revisa el
balance de targets:

```bash
python scripts/e1/build_e1_chip_manifest.py
python scripts/e1/summarize_e1_manifest.py
```

Para preparar E1 con mas clases desde NLCD crudo:

```bash
python scripts/e2/build_e2_multiclass_manifest.py --taxonomy e2_6class
python scripts/e1/summarize_e1_manifest.py --manifest data/processed/e2/chips_e2_6class.jsonl
```
