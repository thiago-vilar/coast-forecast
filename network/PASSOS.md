# Transferência integral e execução futura no cluster

Revisão local: 09/09/2026. A entrega é somente a pasta
`<pasta local do projeto>`, sem compactar ou renomear.

Agora você pode apenas transferir. Os blocos Bash abaixo são para quando decidir
executar no cluster, não para executar no PowerShell do Windows.

## O que acompanha a pasta

Código, testes, requisitos, `.env`, inventário, LSM fracionária ERA5, orografia de
superfície em metros, geometria administrativa RMR e máscaras congeladas.
Não é necessário baixar, registrar ou reconstruir LSM/orografia/RMR no cluster.
As cópias `era5_lsm.npy` e `era5_orography.npy` são entradas da aplicação,
conferidas contra os arquivos registrados; não são resíduos de versão.

Os dados ERA5/ORAS5 já existentes em `/path/to/data_zarr` e o ambiente Conda
`venvAI` ficam fora da entrega e devem ser preservados. A normalização final e
os pesos treinados ainda serão calculados no cluster: isso faz parte da execução.

Não é possível garantir ausência de qualquer erro futuro. A revisão local
valida código, artefatos e os caminhos testados; disponibilidade de GPU, memória,
quota/disco, permissões, alocação e integridade de todos os chunks do acervo remoto
precisam ser conferidas no ambiente de execução. Nada foi executado no cluster
nesta revisão. O escopo dos testes está em `status_deep_learning_cluster.md`.

## Transferir agora, sem iniciar a aplicação

No FileZilla, envie a pasta inteira para `$HOME`, produzindo exatamente
`$HOME/coast-forecast/network`, sem uma segunda pasta homônima dentro dela.
Inclua os arquivos ocultos, principalmente `.env`. Use transferência binária,
sem conversão de finais de linha, e confira que não há transferências com falha.

Se a pasta antiga ainda existir, só a remova pelo FileZilla depois de confirmar
que nenhum processo a está utilizando e que seus checkpoints/resultados não
precisam ser preservados: excluir a pasta apaga também esses resultados.
A simples opção de sobrescrever arquivos não remove sobras antigas.
O único alvo dessa substituição é `$HOME/coast-forecast/network`;
não exclua `$HOME`, `/path/to/data_zarr` ou `venvAI`.
Não é necessário criar ZIP, backup, ambiente Windows ou cópia com outro nome.

Pare aqui se, por enquanto, deseja apenas transferir.

## Execução futura — blocos 1 a 4, na ordem, no mesmo Bash

Use o nó/recurso de computação autorizado pela universidade. Estes comandos
não solicitam alocação ao scheduler. O ambiente anteriormente relatado foi
`venvAI`, Python 3.11.15, PyTorch 2.5.1+cu121 e RTX 3090; ele não foi acessado
nesta revisão. Não reinstale o PyTorch CUDA usando `constraints-tested.txt`,
que descreve o ambiente CPU local. Se a ativação do Conda falhar, carregue o
Conda pelo procedimento já utilizado pela universidade antes de continuar.

### 1. Entrar na pasta e ativar o ambiente

~~~bash
cd $HOME/coast-forecast/network || exit 1
source "$(conda info --base)/etc/profile.d/conda.sh" || exit 1
conda activate venvAI || exit 1
export ENV_MODE=cluster
export OAF_DATA_ROOT=/path/to/data_zarr
export OAF_ARTIFACTS_ROOT="$PWD/artifacts"
export OAF_RUNS_ROOT="$PWD/runs"
export PYTHONDONTWRITEBYTECODE=1
export PYTHONUNBUFFERED=1
unset OAF_LSM_FILE OAF_OROGRAPHY_FILE
export OAF_RUN_NAME=experimento01
export OAF_PRECISION=bf16
python --version
~~~

Usar `python` após ativar o ambiente garante o interpretador do `venvAI`.
Não copie comandos com `...`. Não reutilize uma execução antiga de outro pacote.
Uma GPU sem suporte BF16 exige `OAF_PRECISION=fp16` e nova conferência.

### 2. Conferir a transferência, o acervo montado e a GPU

~~~bash
python -B scripts/preflight.py \
  --stage transfer --env-mode cluster --fold 8 \
  --require-cuda --precision "$OAF_PRECISION" --check-metadata
~~~

Só avance com `PRE-FLIGHT TRANSFER | OK`. A conferência verifica os hashes dos
invariantes e máscaras, correspondência dos pesos RMR, metadados da base,
interoperabilidade NumPy/PyTorch, codec de leitura e operações básicas em CUDA.
O aviso de normalização pendente é esperado. Não é um teste de memória da rede
completa nem uma leitura integral de todos os chunks. Em caso de pendência,
pare e corrija a causa indicada; não force o treino com artefatos provisórios.

### 3. Iniciar uma única execução em segundo plano

Execute este bloco uma única vez. Não inicie simultaneamente a alternativa de
retomada. O lançador repete a conferência e interrompe a sequência se houver falha.
O bloqueio `flock` impede duas cópias deste roteiro de usar os mesmos resultados.

~~~bash
(
  set -euo pipefail
  command -v flock >/dev/null
  mkdir -p runs/logs
  if test -e "runs/logs/${OAF_RUN_NAME}.jsonl" || \
     test -d "runs/checkpoints/${OAF_RUN_NAME}"; then
    echo 'Esta tentativa já tem resultados. Consulte Retomada antes de continuar.'
    exit 1
  fi
  oaf_log="runs/logs/${OAF_RUN_NAME}_execucao.log"
  nohup bash -c '
    exec 9>"$1/runs/logs/execucao.lock"
    flock -n 9 || { echo "Já existe uma execução com este bloqueio."; exit 1; }
    exec python -B -u "$1/scripts/run_cluster.py" \
      --run-name "$2" --fold 8 --epochs 100 \
      --data-root "$3" --precision "$4"
  ' _ "$PWD" "$OAF_RUN_NAME" "$OAF_DATA_ROOT" "$OAF_PRECISION" \
    >> "$oaf_log" 2>&1 < /dev/null &
  oaf_pid=$!
  printf '%s\n' "$oaf_pid" > runs/logs/execucao.pid
  printf 'Processo: %s | Log: %s\n' "$oaf_pid" "$oaf_log"
)
~~~

O arquivo de bloqueio, o PID e os logs são controles/resultados da execução,
não cópias da aplicação. O bloqueio é liberado pelo sistema quando o processo
termina; não apague esse arquivo enquanto uma execução estiver ativa.
`nohup` mantém o processo após desconexão normal, mas não reserva GPU nem
impede encerramento pelo cluster ao terminar a alocação.

A sequência automática é:

1. Conferir GPU, acervo, inventário, LSM, orografia, RMR e máscaras.
2. Gerar `artifacts/stats/norm_stats_fold8.npz` usando todos os 55 anos de treino,
   1960–2014, `year_stride=1`; reutilizar somente estatísticas finais compatíveis.
3. Exigir que o preflight de treino aprove a normalização final.
4. Treinar até 100 épocas, com early stopping, microbatch 1, acumulação 16,
   checkpoint de ativações e a precisão selecionada.
5. Avaliar o melhor checkpoint na validação 2015–2019, com modelo, persistência
   e climatologia ajustada exclusivamente em 1960–2014, nas regiões regional/RMR.
6. Publicar relatórios e o marcador `[CONCLUIDO]` somente após sucesso da sequência.

Na validação, o corte probabilístico é fixo em 0,5. Não são lidos rótulos de
2020–2021 para ajustar uma avaliação de anos anteriores. Os relatórios de
avaliação publicam contagens por data e IC do CSI como razão de somas em blocos
de 30 dias consecutivos; sem suporte suficiente, o IC aparece como `null`/N/E.
O teste cego não faz parte desta execução inicial.

### 4. Acompanhar e reconhecer a conclusão

~~~bash
tail -n 80 -f "runs/logs/${OAF_RUN_NAME}_execucao.log"
~~~

Ctrl+C encerra somente a visualização. Após reconectar, repita o bloco 1 e
somente o bloco 4; não repita o bloco de início por engano.
`[CONCLUIDO]` no fim do log confirma conclusão normal. Apenas ver um PID ou
algumas épocas no log não significa que a sequência terminou.

Resultados esperados:

- `artifacts/stats/norm_stats_fold8.npz`;
- `runs/checkpoints/experimento01/last.pt` e `best_val_crps.pt`, com manifestos;
- `runs/logs/experimento01_summary.json`;
- relatórios `experimento01_validation_<data>.json` e `experimento01_pipeline_<data>.json`.

## Retomada — somente se houver interrupção, não como próxima etapa automática

Confirme que a execução anterior terminou. Após repetir os blocos 1 e 2,
use este bloco no lugar do bloco 3, preservando nome, dobra e total de épocas:

~~~bash
(
  set -euo pipefail
  command -v flock >/dev/null
  mkdir -p runs/logs
  test -f "runs/checkpoints/${OAF_RUN_NAME}/last.pt" || \
    { echo 'Não há época completa para retomar. Consulte as instruções abaixo.'; exit 1; }
  oaf_log="runs/logs/${OAF_RUN_NAME}_execucao.log"
  nohup bash -c '
    exec 9>"$1/runs/logs/execucao.lock"
    flock -n 9 || { echo "A execução anterior ainda está ativa."; exit 1; }
    exec python -B -u "$1/scripts/run_cluster.py" \
      --run-name "$2" --fold 8 --epochs 100 --resume last \
      --data-root "$3" --precision "$4"
  ' _ "$PWD" "$OAF_RUN_NAME" "$OAF_DATA_ROOT" "$OAF_PRECISION" \
    >> "$oaf_log" 2>&1 < /dev/null &
  oaf_pid=$!
  printf '%s\n' "$oaf_pid" > runs/logs/execucao.pid
  printf 'Retomada: %s | Log: %s\n' "$oaf_pid" "$oaf_log"
)
~~~

Depois use o bloco 4. A retomada parte da última época completa e refaz a época
incompleta; snapshots `step_*.pt` não retomam treino. Se o treino já terminou e
a falha ocorreu na avaliação, `--resume last` também permite chegar novamente
à avaliação sem repetir as épocas concluídas.

Se interrompeu durante a normalização, sem diretório/checkpoint/log de treino,
repita o início sem `--resume`; estatísticas incompletas são recalculadas.
Se houve treino mas a primeira época não terminou, não existe `last.pt` retomável:
use outro nome de tentativa ou decida conscientemente descartar apenas essa
tentativa. Não há comando de exclusão automática neste roteiro.

## Teste cego — opcional, somente após congelar o protocolo científico

Não execute agora. Quando as decisões científicas estiverem congeladas, este
bloco avalia 2022–2025 com o melhor checkpoint, sem iniciar outro treino.
A varredura de p* usa exclusivamente 2020–2021 e não os rótulos do teste.

~~~bash
python -B -u evaluate.py --env-mode cluster \
  --checkpoint "runs/checkpoints/${OAF_RUN_NAME}/best_val_crps.pt" \
  --years 2022 2025 --i-am-opening-the-blind-test \
  --out "runs/logs/${OAF_RUN_NAME}_teste_cego.json"
~~~

O relatório não é sobrescrito. Este comando permanece em primeiro plano;
não feche a sessão durante sua execução. Não use o teste cego para escolher
hiperparâmetros. A calibração de p* é uma escolha do corte de evento por CSI,
não uma recalibração da distribuição probabilística.
