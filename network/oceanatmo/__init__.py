"""Rede acoplada oceano–atmosfera para previsão diária de chuva.

Módulos:

``zarr_reader``   leitura eficiente dos stores Zarr v3 (numpy + numcodecs)
``masks``         fração de terra, máscara oceânica de entrada, recortes e pesos
``normalization`` estatísticas robustas por canal e mês, só do treino da dobra
``data_loader``   catálogo causal, Dataset, sampler alinhado aos chunks
``model``         ``OceanAtmoForecastNet`` e o baseline ``AtmoConvUNet``
``losses``        distribuição hurdle + mistura, e a loss composta
``metrics``       contingência, Brier, CRPS, FSS, confiabilidade, bootstrap
``baselines``     persistência e climatologia
``checkpoint``    gravação atômica, EMA, retomada exata, pacote operacional
"""

__version__ = "1.1.0"

__all__ = ["zarr_reader", "masks", "normalization", "data_loader",
           "model", "losses", "metrics", "baselines", "checkpoint"]
