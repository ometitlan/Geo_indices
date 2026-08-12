# E0 Scripts

E0 is data export and local organization.

Google Earth Engine scripts are still in `scripts/gee/` because they are copied
into the Earth Engine editor. Local organization scripts live here.

```powershell
python scripts\e0\organize_gee_e0_exports.py --source <carpeta_descargas>
```

Para un backfill de `nlcd_raw`, el script acepta archivos
`e0_<region>_nlcd_raw.tif` siempre que `data/raw/e0/<region>/` ya contenga
`naip.tif` y `nlcd.tif`.
