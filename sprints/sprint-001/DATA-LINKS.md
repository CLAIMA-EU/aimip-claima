# ERA5 packs: download links (for machines without Levante access)

On Levante you need none of this: the packs are in `/work/ab0995/a270308/sprint-era5/<pack>`.

The links below work **until 17 December 2026** (DKRZ Swift). Each `.nc` file is about 13.5 GB; a pack (three years)
is about 38 GB. We measured about 96 MB/s, so a pack takes about 7 minutes. The link lists are also in
[`links/`](links/) as `<file name> <link>`, one file per line.

## Download a whole pack and check it

```bash
P=era5-ace2-2000-2002                      # or era5-ace2-1990-1992, era5-ace2-2010-2012
mkdir -p <run root>/data/$P && cd <run root>/data/$P
curl -fsSL -o $P.urls https://raw.githubusercontent.com/CLAIMA-EU/aimip-claima/sprint-001/sprints/sprint-001/links/$P.urls
while read f u; do curl -fL --retry 5 -o "$f" "$u"; done < $P.urls
sha256sum -c SHA256SUMS                    # every file: OK
```

Then install aimip-claima on your machine (`docs/installation.md`) and use `--data <run root>/data/$P` in
[`FINE-TUNING.md`](FINE-TUNING.md) step 2 or [`SPRINT-GUIDE.md`](SPRINT-GUIDE.md) step 2. The `README.md` of each pack says
how the files were made.

## era5-ace2-1990-1992

- [era5_ace2_1990.nc](https://swift.dkrz.de/v1/dkrz_035d8f6ff058403bb42f8302e6badfbc/sprint-era5-ace2/era5-ace2-1990-1992/era5_ace2_1990.nc?temp_url_sig=cf78b7d5bbb8b22b77b8feac3514a7e804692943&temp_url_expires=1797544097)
- [era5_ace2_1991.nc](https://swift.dkrz.de/v1/dkrz_035d8f6ff058403bb42f8302e6badfbc/sprint-era5-ace2/era5-ace2-1990-1992/era5_ace2_1991.nc?temp_url_sig=6a3ab9ad040ae48cc4a52141be2872e1eb475333&temp_url_expires=1797544098)
- [era5_ace2_1992.nc](https://swift.dkrz.de/v1/dkrz_035d8f6ff058403bb42f8302e6badfbc/sprint-era5-ace2/era5-ace2-1990-1992/era5_ace2_1992.nc?temp_url_sig=b372d1cfdb6bc1bffc50daed5260592a046ece89&temp_url_expires=1797544098)
- [README.md](https://swift.dkrz.de/v1/dkrz_035d8f6ff058403bb42f8302e6badfbc/sprint-era5-ace2/era5-ace2-1990-1992/README.md?temp_url_sig=57c9187ab44a7285714ad0cf0134eabbb01caff6&temp_url_expires=1797544098)
- [SHA256SUMS](https://swift.dkrz.de/v1/dkrz_035d8f6ff058403bb42f8302e6badfbc/sprint-era5-ace2/era5-ace2-1990-1992/SHA256SUMS?temp_url_sig=cefa8c8a6e689e33ec18b92f67a02d56febd8bb5&temp_url_expires=1797544099)

## era5-ace2-2000-2002

- [era5_ace2_2000.nc](https://swift.dkrz.de/v1/dkrz_035d8f6ff058403bb42f8302e6badfbc/sprint-era5-ace2/era5-ace2-2000-2002/era5_ace2_2000.nc?temp_url_sig=3ccbcc43bd171359d4791b9fa7e683cb033d8b26&temp_url_expires=1797544099)
- [era5_ace2_2001.nc](https://swift.dkrz.de/v1/dkrz_035d8f6ff058403bb42f8302e6badfbc/sprint-era5-ace2/era5-ace2-2000-2002/era5_ace2_2001.nc?temp_url_sig=8394365765166930e6b37ccfd617860cb3dd3df0&temp_url_expires=1797544099)
- [era5_ace2_2002.nc](https://swift.dkrz.de/v1/dkrz_035d8f6ff058403bb42f8302e6badfbc/sprint-era5-ace2/era5-ace2-2000-2002/era5_ace2_2002.nc?temp_url_sig=8f3df39822f8f4de93264325595d68d7496e7c27&temp_url_expires=1797544099)
- [README.md](https://swift.dkrz.de/v1/dkrz_035d8f6ff058403bb42f8302e6badfbc/sprint-era5-ace2/era5-ace2-2000-2002/README.md?temp_url_sig=04d2d174e8302ae6eecf1fcc955fa203e94793eb&temp_url_expires=1797544100)
- [SHA256SUMS](https://swift.dkrz.de/v1/dkrz_035d8f6ff058403bb42f8302e6badfbc/sprint-era5-ace2/era5-ace2-2000-2002/SHA256SUMS?temp_url_sig=5342e097d1260bc8a42f45f58be91f3760d28339&temp_url_expires=1797544100)

## era5-ace2-2010-2012

- [era5_ace2_2010.nc](https://swift.dkrz.de/v1/dkrz_035d8f6ff058403bb42f8302e6badfbc/sprint-era5-ace2/era5-ace2-2010-2012/era5_ace2_2010.nc?temp_url_sig=f66f9c38a2b5bfe0a4a0b020841b2283dd8248e6&temp_url_expires=1797544100)
- [era5_ace2_2011.nc](https://swift.dkrz.de/v1/dkrz_035d8f6ff058403bb42f8302e6badfbc/sprint-era5-ace2/era5-ace2-2010-2012/era5_ace2_2011.nc?temp_url_sig=f450ee45c72f51c5befa3ba972e63d001d02c047&temp_url_expires=1797544100)
- [era5_ace2_2012.nc](https://swift.dkrz.de/v1/dkrz_035d8f6ff058403bb42f8302e6badfbc/sprint-era5-ace2/era5-ace2-2010-2012/era5_ace2_2012.nc?temp_url_sig=8a75d8d63132bf0b2ffc99e85881361c5e1793e4&temp_url_expires=1797544101)
- [README.md](https://swift.dkrz.de/v1/dkrz_035d8f6ff058403bb42f8302e6badfbc/sprint-era5-ace2/era5-ace2-2010-2012/README.md?temp_url_sig=8f0949548aae1ed4f8055c35aedc2cb3011147c1&temp_url_expires=1797544101)
- [SHA256SUMS](https://swift.dkrz.de/v1/dkrz_035d8f6ff058403bb42f8302e6badfbc/sprint-era5-ace2/era5-ace2-2010-2012/SHA256SUMS?temp_url_sig=5f717bf4abb0f1753e3939416ef88cf722abaff7&temp_url_expires=1797544101)

