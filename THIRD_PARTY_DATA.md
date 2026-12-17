# Data sources, licences and acknowledgements

WellLogBench is built on public well data. The repository's licence ([LICENSE](LICENSE), CC BY 4.0) covers what the
WellLogBench authors made: the code, the documentation, and the benchmark's questions, reference answers and contexts.
It does not replace the terms of the well data these were made from, and it grants no rights that the data's suppliers
have not granted. Keep the attributions below when you redistribute the benchmark or anything derived from it. None of
the suppliers endorses WellLogBench, WellLogLLM or their interpretations.

This repository stores no well log. `welllogbench download` fetches the benchmark from
[huggingface.co/datasets/EnergyAI-MBZUAI/WellLogBench](https://huggingface.co/datasets/EnergyAI-MBZUAI/WellLogBench), and the example
wells of the page (`welllogbench ui`) ship with [Petrophys](https://welllogbench.com/petrophys/). The LAS files of the
40 benchmark wells, their formation tables and the lithology codes are in the dataset's [`wells/`](https://huggingface.co/datasets/EnergyAI-MBZUAI/WellLogBench/tree/main/wells) folder, with
the same terms beside them.

## The benchmark

| Basin | Wells | Questions | Supplier of the well data | Terms of the well data |
|---|---|---|---|---|
| GeoLink (North Sea) | 20 | 667 | GEOLINK; Norwegian Offshore Directorate | Norwegian Licence for Open Government Data (NLOD) 2.0 |
| COSTA (Middle East) | 15 | 271 | Costa Gomes, Geiger and Arnold, Heriot-Watt University | CC BY |
| Danish | 5 | 137 | Geological Survey of Denmark and Greenland (GEUS) | GEUS's terms for free Danish subsurface data; formation tops CC BY 4.0 |

**What WellLogBench changed.** It converted and resampled the logs, derived petrophysical curves from them with
Petrophys, computed the statistics in the contexts, and built its questions and reference answers on top of them. The
contexts and the answers are interpretations by the WellLogBench authors, not the suppliers' measurements, and the
suppliers are not responsible for them.

### GeoLink

Contains data under the Norwegian licence for Open Government data (NLOD) distributed by GEOLINK and by the Norwegian
Offshore Directorate. WellLogBench has changed the information as described above.

- **Well logs and lithology interpretations.** We thank GEOLINK (<https://www.geolink-s2.com/>) for providing the North
  Sea well logs and lithology interpretations, released through the MalenoV repository (Rutherford Ildstad and Bormann,
  2017, <https://github.com/bolgebrygg/MalenoV>) under [NLOD 2.0](https://data.norge.no/nlod/en/2.0). The release's
  licence file asks every publication that uses the data to cite the MalenoV repository and the licence, and to
  attribute and acknowledge GEOLINK for providing the data.
- **How we obtained them.** Through the well-log imputation benchmark of Gama et al. ("Imputation in Well Log Data: A
  Benchmark for Machine Learning Methods", *Computers & Geosciences*, 2025,
  [doi:10.1016/j.cageo.2024.105789](https://doi.org/10.1016/j.cageo.2024.105789); processed datasets,
  [doi:10.5281/zenodo.10987946](https://doi.org/10.5281/zenodo.10987946), CC BY 4.0).
- **Formation tops.** The stratigraphic picks of the Norwegian Offshore Directorate, formerly the Norwegian Petroleum
  Directorate ([FactPages](https://factpages.sodir.no/)), under NLOD.

### COSTA

We thank Jorge Costa Gomes, Sebastian Geiger and Daniel Arnold (Heriot-Watt University) for the COSTA model: *COSTA
MODEL: Hierarchical carbonate reservoir benchmarking case study*, Heriot-Watt University,
[doi:10.17861/6e36e28d-50d9-4e31-9790-18db4bce6e5d](https://doi.org/10.17861/6e36e28d-50d9-4e31-9790-18db4bce6e5d),
licensed CC BY on the publisher's record; described in "The Design of an Open-Source Carbonate Reservoir Model",
*Petroleum Geoscience*, 2022, [doi:10.1144/petgeo2021-067](https://doi.org/10.1144/petgeo2021-067).

### Danish

Source of the well data: the Geological Survey of Denmark and Greenland (GEUS).

- **Well data.** Released well data from GEUS's
  [Subsurface Data Denmark](https://eng.geus.dk/products-services-facilities/data-and-maps/subsurface-data-denmark/)
  portal, used under GEUS's
  [terms for free Danish subsurface data](https://data.geus.dk/ugdata2d3d/terms_20230919.pdf). Under these terms GEUS
  keeps all ownership, copyright and other rights to the data, and interpretations and other products derived from the
  data may be passed on. GEUS's rights must be respected in accordance with those terms. GEUS takes no responsibility
  for the quality, reliability or accuracy of the data, or for their fitness for any purpose.
- **Formation tops.** GEUS, *Formation tops for deep exploration wells drilled in Denmark*, version 1.4,
  [doi:10.22008/FK2/RJ35BW](https://doi.org/10.22008/FK2/RJ35BW), CC BY 4.0.

## Pictures and example wells

The pictures in `README.md` and `docs/` show the page working on well 30/6-5, a GeoLink well that ships with
Petrophys, not with this repository. The page's other example wells (GeoLink, COSTA, Taranaki) ship with Petrophys too.
For the North Sea example wells that Petrophys ships without formation tops (15/9-14, 16/7-1, 25/5-1), the page carries
them in `welllogbench/ui/examples/formations_geolink.csv`: the stratigraphic picks of the Norwegian Offshore
Directorate ([FactPages](https://factpages.sodir.no/)), from the workbook of the GeoLink release, under NLOD.
Their full notices are in Petrophys's
[THIRD_PARTY_DATA.md](https://github.com/sambalshikhar/petrophys/blob/main/THIRD_PARTY_DATA.md). For 30/6-5 the
GeoLink terms above apply: the pictures contain data under the Norwegian licence for Open Government data (NLOD)
distributed by GEOLINK and by the Norwegian Offshore Directorate, shown with Petrophys's interpretation added.

## The models

WellLogLLM-3.7B ([EnergyAI-MBZUAI/WellLogLLM-3.7B](https://huggingface.co/EnergyAI-MBZUAI/WellLogLLM-3.7B), with GGUF
builds at [EnergyAI-MBZUAI/WellLogLLM-3.7B-GGUF](https://huggingface.co/EnergyAI-MBZUAI/WellLogLLM-3.7B-GGUF)) is
post-trained from [K2-Horizon-3.7B](https://huggingface.co/IFM/K2-Horizon-3.7B) of the Institute of Foundation Models,
Mohamed bin Zayed University of Artificial Intelligence, which is released under the Apache License 2.0. The model code,
tokenizer and chat template on the WellLogLLM pages are K2-Horizon's and stay under the Apache License 2.0; the post-trained weights
are released under CC BY 4.0. The post-training data were built with Petrophys from GeoLink wells outside the
benchmark, under the GeoLink terms above.

## Acknowledgements

We thank the organizations and authors above for releasing their data, and the domain experts from ThinkOnward for
their contributions to defining the problem scope and validating the benchmark requirements.
