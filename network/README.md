# Deep Learning Forecast

Aplicação Python/PyTorch para previsão probabilística diária de chuva D0…D+8,
com ERA5 e ORAS5. A pasta integral inclui inventário, LSM, orografia em metros,
geometria RMR e máscaras verificadas, para uso em `$HOME/coast-forecast/network`.
Os dados existentes em `/path/to/data_zarr` são usados diretamente no cluster.
Não contém modelos NWP, clientes SSH, downloads automáticos nem submissão
automática de jobs. O roteiro completo de transferência e execução está em
[PASSOS.md](PASSOS.md); o estado verificado está em
[status_deep_learning_cluster.md](status_deep_learning_cluster.md).

A aplicação implementa o contrato de chuva de **1 mm**. Pesos/estatísticas antigos
não podem ser usados silenciosamente.
O painel técnico completo da rede está em
[painel_arquitetura_rede.md](painel_arquitetura_rede.md).

## O que está pronto e o que não está

- Código modular, testes de CPU, inventário, rotulagem, carregamento por chunks,
  treino/validação, avaliação regional/RMR, inferência e painel no terminal.
- Checkpoints com pesos crus, EMA, AdamW, scheduler, AMP, RNG, early stopping,
  configuração e identidades verificadas antes da carga.
- Pasta de código sem dados, credenciais, ambiente virtual ou resultados antigos.
- LSM/orografia/RMR registrados e máscaras congeladas, sem indicadores provisórios.
- O relatório anterior registra benchmark e teste curto em RTX 3090 no venvAI.
  A entrega não contém pesos treinados nem métricas de um treino completo.
- O comando `python3 -B -u scripts/run_cluster.py --run-name experimento01`
  confere a entrega e a GPU, gera a normalização final pendente no cluster e
  executa treino/avaliação da validação. Consulte PASSOS.md para manter a
  execução ativa após desconexão e para retomar checkpoints.
- A transferência é da pasta `deep_learning_forecast` inteira, com `.env` e
  `artifacts`. `scripts/prepare_transfer.py` apenas confere a pasta, sem criar
  cópias ou arquivos compactados. A normalização pendente é concluída no cluster;
  o treino só começa com estatísticas finais válidas.
- Na validação histórica, p*=0,5. Para avaliar anos posteriores a 2021, a execução
  calibra p* em 2020–2021, sem usar anos futuros/avaliados, e publica as contagens
  por data e IC do CSI por bootstrap de blocos de 30 dias. Atrasos reais de publicação
  ERA5/ORAS5 continuam exigindo um contrato operacional externo.

## Estrutura

```text
deep_learning_forecast/
  PASSOS.md                  # roteiro completo para o cluster
  config.py                  # caminhos, domínio e parâmetros
  data_loader.py, model.py    # interfaces públicas
  train.py                   # treino e validação, GPU única
  evaluate.py                # modelo + baselines, RMR/regional
  predict.py                 # entradas causais, NPZ + JSON de previsão
  run_pipeline.py            # treino -> avaliação -> painel consolidado
  oceanatmo/
    zarr_reader.py           # subconjunto explícito Zarr v3 bytes/zstd
    data_loader.py           # janelas, rótulos e sampler por chunk anual
    normalization.py         # estatísticas por dobra, schema v2
    invariants.py, masks.py  # fontes, campos, polígonos e pesos separados
    deployment.py           # integridade/compatibilidade dos artefatos da entrega
    model.py                 # OceanAtmoForecastNet e ablações
    losses.py, metrics.py    # hurdle deslocado, classes e verificação
    baselines.py             # climatologia por pixel/dia do ano
    verification.py          # adaptação dos baselines à avaliação pareada
    checkpoint.py            # best/last/snapshots, SHA-256
    reporting.py             # painel técnico + métricas e JSON estrito
  scripts/
    preflight.py, show_panel.py, prepare_transfer.py, run_cluster.py
    build_inventory.py, register_invariants.py, build_masks.py, build_stats.py
    compute_baselines.py, benchmark.py
  tests/                     # regressões e integração; sem SSH
  artifacts/
    inventory/, invariants/, masks/, stats/
  runs/
    checkpoints/, logs/, forecasts/
  .env                       # perfil do cluster, pronto para transferência
  .env.example, .env.cluster.example
  requirements.txt, constraints-tested.txt, pyproject.toml
```

## Dados e rotulagem

O inventário local auditado contém ERA5 1950–2025 (76 stores) e ORAS5 1958–2025
(68 stores). O período de modelagem começa em 1960. A auditoria completa verifica
**metadados, coordenadas e datas**, não o conteúdo integral de todos os chunks.

| Entrada | Uso |
|---|---|
| cape, msl, slhf, sshf, sst, t2m, tcwv, tp, u10, v10 | 10 canais atmosféricos sobre continente e oceano |
| q, u, v, w, z em 850/500/200 hPa | 15 canais adicionais; 25 canais atmosféricos efetivos |
| sohtc300, somxl010, sosaline, sossheig, sosstsst | 5 canais oceânicos mensais, ramo separado |
| Posição, fração terra, validade oceânica, distância aproximada a terra, orografia opcional | 6 canais-base + 1 canal ERA5 quando disponível |

A grade é 241×481 em 0,25 grau; alvo regional 41×25, 2°S–12°S/40°W–34°W.
Isto não é resolução de bairro. A temperatura em níveis e níveis verticais
adicionais não existem no acervo atual e não foram inventados.

Entradas rápidas: D−16…D−1. Ramo lento: D−64…D−17, médias em 12 blocos de 4 dias.
ORAS5: últimos 12 meses inteiramente encerrados, com atraso adicional configurável.
Fim do mês não prova disponibilidade operacional: o contrato de publicação precisa
ser definido antes de uso em tempo real.

Alvos: tp em metros × 1000, **sem arredondar**, acumulado de 24 h UTC−03.
D0 cobre [D,D+1); D+8 cobre [D+8,D+9): o último acumulado termina em 216 h.

| Classe | Acumulado mm/24 h |
|---|---|
| C0 | <1 |
| C1 | 1 até <10 |
| C2 | 10 até <20 |
| C3 | 20 até <50 |
| C4 | 50 até <100 |
| C5 | ≥100 |

Igualdade entra na classe superior. Ausentes/negativos: classe −1 e peso zero.
São classes **do projeto**, não uma taxonomia universal de intensidade WMO.
O corte de dia úmido em 1 mm e os índices R10/R20 são consistentes com
[Climdex/ETCCDI](https://www.climdex.org/learn/indices/).
Não confundir mm/24 h com intensidade em mm/h. ≥25 mm é métrica legada opcional.

## Arquitetura e distribuição

OceanAtmoForecastNet combina U-Net, ConvLSTM em três escalas, ramo lento,
encoder oceânico com convoluções parciais e atenção temporal, acoplamento
FiLM/cross-attention e atenção global no gargalo. Não é o multimesh GraphCast.

| Bloco | Configuração inicial |
|---|---|
| Encoder | 64/128/192/256/384 canais; conv3, stride2 nos downsamplings, GroupNorm, SiLU, residuais |
| Resoluções | 241×481 → 121×241 → 61×121 → 31×61 → 16×31 |
| ConvLSTM rápido | escalas 2/3/4, hidden 192/256/384, kernel3, sigmoid/tanh |
| Ramo lento | conv3 stride4 duas vezes; ConvLSTM no gargalo |
| Oceano | 32/64/128/256; latent256; atenção temporal4 cabeças, idade do dado |
| Processador latente | 6 blocos; convolução local + atenção global8 cabeças, posição senoidal fixa |
| Decoder | bilinear para tamanho dos skips + conv3/residuais; recorte antes da cabeça |
| Cabeça | hidden128, embedding de lead, conv1; saída [B,9,10,41,25] para K=3 |
| Saída | sigmoid ocorrência, softmax K pesos, softplus forma/escala; classes e excedências da mesma CDF |
| Parâmetros | Contados pelo código; o total muda conforme o stack estático de 6 ou 7 canais |

Contrato `shifted_hurdle_v2`: abaixo de 1 mm, alvo probabilístico censurado em
zero; ramo molhado Y=1+Z, Z mistura de 3 Gamma. Alternativa lognormal disponível
(sigma limitado a 5 para evitar overflow). **Não é Gamma truncada.**
Na observação exatamente 1 mm, somente a densidade usa excesso epsilon=1e−6 mm.
Amostras, CDF, média e probabilidade de chuva usam o mesmo contrato.
A média prevista é da chuva censurada; MAE/RMSE comparam-na com o acumulado bruto.
CRPS usa o alvo censurado. A censura não altera as classes inteiras.

Não há duas cabeças conflitantes: as seis probabilidades de classe derivam das
diferenças de CDF. Softmax também é usado nas atenções. As ablações desligam
oceano, processador global e recorrência por flags.

## Treino, pesos e retomada

Normalização mensal mediana/IQR por canal, ajustada **só no treino da dobra**.
A amostragem distribui quotas entre todos os anos/dias, em vez de encher o
reservatório apenas com os primeiros anos. tp usa log1p(mm), CAPE usa log1p.
Estatísticas têm hashes das matrizes, contrato dos canais/domínio/anos/inventário.

Padrão: AdamW lr=2e−4, betas=(0,9;0,95), weight decay=1e−4; warmup5%+cosseno
até 2e−6; clipping L2=1; EMA=0,9999; até100 épocas; paciência15.
Microbatch1 × acumulação16; workers0; cache256 MB **por store/processo**; BF16
quando suportado; CPU FP32. Esses valores são ponto de partida, não ótimos medidos.

Loss = 1 NLL + 0,1 BCE excedências + 0,1 FSS suave + 0,05 gradiente.
RPS auxiliar tem peso0 por padrão, mas é sempre medido.
Componente principal cobre terra+mar ponderados por área, com adicionais
0,5 terra e 0,3 RMR. Avaliação terrestre usa pesos próprios.
Alvos inválidos saem de todos os termos/denominadores e das arestas espaciais.
Na Gamma, NLL diferencia todos os parâmetros; auxiliares baseados em gammainc
não diferenciam shape. Essa limitação do backend é explícita.

Rolling-origin com nove dobras, todas encerrando validação até2019.
Dobra8: treino1960–2014, validação2015–2019; 2020–2021 reservados para calibração,
2022–2025 para teste. Embargo conservador73 dias nas duas pontas de cada split,
com todos os alvos mantidos no split. Baselines usam o **mesmo catálogo**.
Este esquema remove dias de avaliação: não compare números com tabelas anteriores
que usavam todos os dias sem refazer os cálculos.

`last.pt` e `epoch_*.pt` retomam épocas completas. `step_*.pt`, salvos a cada
500 atualizações e em sinais tratados, preservam estado parcial para inspeção
ou inferência, mas **não retomam treino**. Após interrupção, refaz-se a época
incompleta; antes da primeira época completa pode não existir `last.pt`.
Há retenção das últimas3 épocas e últimos3 snapshots; best é preservado.
SHA-256 detecta corrupção, não autenticidade de arquivos de terceiros.
Nunca carregue checkpoints pickle não confiáveis. DDP está bloqueado nesta versão.

## Avaliação e painel

`train.py` imprime painel técnico e métricas da última validação ao terminar.
`evaluate.py` imprime resultados do checkpoint selecionado por região/lead/limiar.
`run_pipeline.py` consolida treino, validação e teste **quando solicitado**.

Métricas: accuracy multiclasses, balanced accuracy, macro-F1, precisão/recall/F1
por classe, matriz de confusão, MAE/RMSE, CRPS empírico amostrado, RPS,
Brier, CSI, ETS, POD, FAR, frequency bias, FSS1/3/5 células e confiabilidade.
N/E no terminal e null no JSON significam “não estimável”, nunca zero.

Persistência e climatologia são pareadas com as mesmas datas/células válidas.
Climatologia só usa treino, avança a data de cada lead e alinha anos bissextos.
BSS/RPSS e diferenças de CSI são calculados. CRPSS contra persistência é disponível.
**CRPS contínuo climatológico não é estimado** a partir de simples frequências/média.
O corte probabilístico p* é varrido na calibração reservada somente para avaliar
anos posteriores a ela; validação histórica usa 0,5. A seleção maximiza o CSI
regional ponderado agregado entre leads/limiares para cada previsor. Persistência
binária não muda com p* entre 0 e 1. O CSI recebe IC por bootstrap em blocos
contíguos de 30 dias, como razão de somas; lacunas não são tratadas como dias
consecutivos e suporte insuficiente resulta em N/E. Esse IC é por previsor,
não um intervalo para a diferença de CSI entre dois previsores.

O fluxo de execução documentado está pronto para transferência, não equivale a
um modelo já treinado nem garante ausência de falhas futuras de infraestrutura.
O baseline tabular é uma extensão não implementada e não é chamado pelo fluxo
padrão. A varredura p* não recalibra a distribuição probabilística; a exportação
com calibrador operacional permanece indisponível. Nenhum desses recursos é
necessário para treino, avaliação pareada ou previsão com o checkpoint original.

Os preparadores opcionais de invariantes não são executados no cluster:
`fetch_copernicus_invariants.py` requer `cdsapi`, `xarray` e `netCDF4`, e a
preparação a partir de malhas/composição IBGE requer `geopandas` e `openpyxl`.
Essas dependências de aquisição não integram os requisitos de execução.
As fontes já estão preparadas e incluídas, sem credenciais.

O painel distingue resultados medidos, configuração, diagnóstico com limites,
artefatos provisórios e teste não executado. JSONs completos ficam em runs/logs.
Para ver somente a configuração sem treinar:

```powershell
python scripts/show_panel.py
python scripts/preflight.py --stage transfer
python -m pytest -q
```
