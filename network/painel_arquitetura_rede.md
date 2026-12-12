# Painel da arquitetura da rede de previsão de chuva

## 1. Objetivo

Construir uma rede probabilística para prever acumulados de chuva de 24 horas
na área regional e na RMR, para os leads D0 a D+8, usando exclusivamente as
entradas históricas ERA5 e ORAS5 disponíveis no inventário. A rede não mistura
saídas de NWP, não acessa SSH e não baixa dados durante a execução.

O alvo operacional é um campo espacial regional de 41 × 25 células na grade de
0,25 grau, correspondente a 2°S–12°S e 40°W–34°W. A entrada atmosférica usa um
contexto maior para permitir que o modelo enxergue sistemas que chegam à região.

## 2. Inventário e uso das variáveis

O acervo contém 15 variáveis ERA5 de atmosfera e 5 variáveis ORAS5 de oceano.
As cinco variáveis de nível vertical existem em três níveis, portanto geram 15
canais efetivos adicionais.

| Grupo | Variáveis | Uso na rede |
|---|---|---|
| ERA5 superfície | `cape`, `msl`, `slhf`, `sshf`, `sst`, `t2m`, `tcwv`, `tp`, `u10`, `v10` | Estado termodinâmico, pressão, superfície, umidade, chuva acumulada e vento |
| ERA5 níveis | `q`, `u`, `v`, `w`, `z` em 850, 500 e 200 hPa | Umidade, circulação, movimento vertical e estrutura dinâmica |
| ORAS5 oceano | `sohtc300`, `somxl010`, `sosaline`, `sossheig`, `sosstsst` | Conteúdo de calor, profundidade de mistura, salinidade, nível do mar e SST oceânica |
| Campos estáticos | latitude, longitude, cos(latitude), fração de terra, validade oceânica, distância aproximada à terra e orografia | Sete canais de geometria, máscara e relevo; idade/disponibilidade mensal são entradas separadas |

O ramo atmosférico trabalha com os campos sobre continente e oceano. O ramo
oceânico usa uma máscara dinâmica de validade e a idade do último campo mensal;
assim, ausência de uma observação oceânica não é confundida com valor físico
zero. A chuva `tp` é convertida de metro para mm e permanece em ponto flutuante,
sem arredondamento para formar o alvo contínuo.

## 3. Rotulagem dos dados

### 3.1 Janela causal

Para uma data de emissão `D`:

- entrada rápida: dias D−16 a D−1;
- entrada lenta: dias D−64 a D−17, agregados em 12 blocos de quatro dias;
- oceano: 12 meses completos encerrados antes de D, com atraso adicional
  configurável;
- alvo D0: acumulado no intervalo [D, D+1);
- alvo D+8: acumulado no intervalo [D+8, D+9).

Nenhum campo posterior à data de emissão entra como entrada. Amostras sem dados
válidos no alvo recebem máscara de validade zero e não contribuem para loss ou
métrica.

### 3.2 Classes meteorológicas inteiras

As classes são auxiliares e derivadas do mesmo acumulado contínuo usado na
regressão:

| Classe | Acumulado em 24 h |
|---|---:|
| C0 | menor que 1 mm |
| C1 | de 1 a menor que 10 mm |
| C2 | de 10 a menor que 20 mm |
| C3 | de 20 a menor que 50 mm |
| C4 | de 50 a menor que 100 mm |
| C5 | 100 mm ou mais |

As fronteiras pertencem à classe superior. NaN, infinito e acumulado negativo
recebem classe inválida e peso zero. A classificação não substitui a medição
em milímetros e não é apresentada como uma taxonomia universal da OMM.

### 3.3 Distribuição probabilística do alvo

A saída usa um modelo hurdle deslocado:

1. uma probabilidade sigmoide de chuva maior ou igual a 1 mm;
2. para a parte molhada, `Y = 1 + Z`;
3. `Z` é uma mistura de três distribuições Gamma;
4. os limites das classes e as probabilidades de excedência são calculados da
   mesma CDF da mistura.

O `Softmax` normaliza os três pesos da mistura. `Softplus` mantém forma e escala
positivas. O acumulado médio previsto é censurado em zero para a parte seca.
Isso evita treinar uma cabeça de classe incompatível com a regressão contínua.

## 4. Tipo de rede e combinação escolhida

A implementação usa `OceanAtmoForecastNet`, uma arquitetura híbrida formada por:

- encoder U-Net para extrair estruturas espaciais multiescala;
- ConvLSTM para transportar evolução temporal e memória de eventos;
- ramo lento para tendências sinópticas e pré-condicionamento de maior escala;
- encoder oceânico com convoluções parcialmente mascaradas e atenção temporal;
- acoplamento atmosfera-oceano por FiLM e cross-attention;
- processador latente com convolução local e atenção global;
- decoder U-Net para recuperar detalhe espacial;
- cabeça probabilística por lead.

Esta combinação mantém a estrutura espacial da U-Net, a memória temporal da
ConvLSTM e a informação oceânica mensal em um ramo separado. Sua vantagem
precisa ser medida com ablações; não é uma implementação multimalha do
GraphCast; a atenção global funciona sobre a grade regular recortada.

## 5. Arquitetura completa

### 5.1 Encoder atmosférico

| Estágio | Canais | Operação | Grade aproximada |
|---|---:|---|---:|
| E0 | 64 | convolução 3×3, normalização de grupos, SiLU, residual | 241 × 481 |
| E1 | 128 | convolução 3×3, stride 2 | 121 × 241 |
| E2 | 192 | convolução 3×3, stride 2 + ConvLSTM | 61 × 121 |
| E3 | 256 | convolução 3×3, stride 2 + ConvLSTM | 31 × 61 |
| E4 | 384 | convolução 3×3, stride 2 + ConvLSTM | 16 × 31 |

O stride 2 reduz a grade nos níveis do encoder. Não há max-pooling: o
downsampling é aprendido pelas convoluções. GroupNorm é usado para manter
estabilidade com microbatch 1.

### 5.2 Memória temporal rápida e lenta

O ramo rápido percorre as sequências diárias nas escalas E2, E3 e E4. Cada
ConvLSTM usa kernel 3×3, portas com `sigmoid` e estado candidato com `tanh`.
O ramo lento aplica duas convoluções com stride 4 e uma ConvLSTM no gargalo,
recebendo os 12 blocos de quatro dias.

O estado inicial é zero; o último estado
temporal é enviado ao acoplamento latente. Dropout 0,10 e stochastic depth 0,05
funcionam apenas durante o treinamento.

### 5.3 Ramo oceânico

O ramo oceânico usa convoluções mascaradas com larguras 32, 64, 128 e 256.
Valores inválidos não são agregados como se fossem água física. A máscara de
validade mensal e a idade do campo entram como canais auxiliares. Uma atenção
temporal de quatro cabeças pondera os 12 meses, permitindo que o modelo escolha
quais estados oceânicos são relevantes para cada emissão.

### 5.4 Acoplamento e processador latente

No gargalo atmosférico/oceânico:

- FiLM modula características atmosféricas com estatísticas oceânicas;
- cross-attention de quatro cabeças permite consulta entre os ramos;
- seis blocos latentes combinam convolução local e Multi-Head Attention global
  de oito cabeças;
- codificação posicional senoidal fixa preserva latitude/longitude relativas;
- a porta de acoplamento começa próxima de zero para evitar instabilidade inicial.

### 5.5 Decoder e cabeça de saída

O decoder usa interpolação bilinear para o tamanho exato do skip correspondente,
concatenação, convolução 3×3, GroupNorm, SiLU e bloco residual. O recorte para
41 × 25 ocorre antes da cabeça final.

A cabeça possui convolução de 128 canais, bloco residual e embedding específico
para cada um dos nove leads. A saída bruta tem forma:

```text
[batch, 9 leads, 10 parâmetros, 41 latitude, 25 longitude]
```

Os 10 parâmetros são a ocorrência e os parâmetros da mistura Gamma. As seis
probabilidades de classe não são uma segunda cabeça: são derivadas da CDF.

## 6. Ativações e normalizações

| Local | Ativação/normalização | Motivo |
|---|---|---|
| Convoluções/residuais | SiLU | Gradiente suave em variáveis contínuas |
| ConvLSTM | sigmoid nas portas, tanh no estado | Dinâmica recorrente estável |
| Pesos da mistura | Softmax | Pesos positivos que somam 1 |
| Forma/escala Gamma | Softplus | Parâmetros estritamente positivos |
| Probabilidade de chuva | Sigmoid | Probabilidade entre 0 e 1 |
| Atenção | Softmax interno | Soma dos pesos de atenção igual a 1 |
| Encoder | GroupNorm | Estabilidade com batch pequeno |

Não se usa Softmax diretamente sobre o campo de chuva. Aplicá-lo ao acumulado
forçaria soma 1 entre pixels e produziria uma distribuição espacial artificial.

## 7. Hiperparâmetros iniciais

| Parâmetro | Valor inicial |
|---|---:|
| Leads | 0 a 8 |
| Histórico rápido | 16 dias |
| Histórico lento | 64 dias em blocos de 4 |
| Meses oceânicos | 12 |
| Batch físico | 1 |
| Acumulação de gradiente | 16 passos |
| Épocas máximas | 100 |
| Early stopping | paciência 15 |
| Otimizador | AdamW |
| Learning rate | 2 × 10⁻⁴ |
| Betas | (0,90; 0,95) |
| Weight decay | 1 × 10⁻⁴ |
| Warmup | 5% dos passos |
| Scheduler | cosseno até 2 × 10⁻⁶ |
| Clipping | norma L2 máxima 1 |
| EMA | decaimento 0,9999 |
| Dropout | 0,10 |
| Stochastic depth | 0,05 |
| Componentes Gamma | 3 |

Esses valores são uma configuração inicial reproduzível, não valores ótimos
garantidos. Ajustes devem ser feitos usando somente treino e validação, nunca o
teste cego.

## 8. Função de perda

A loss total é calculada apenas em alvos válidos e ponderada por área, latitude,
fração de terra e região de avaliação:

```text
L = 1,00 L_NLL
  + 0,10 L_BCE_excedência
  + 0,10 L_FSS_suave
  + 0,05 L_gradiente
```

- `L_NLL`: verossimilhança da hurdle Gamma;
- `L_BCE_excedência`: consistência probabilística dos limiares;
- `L_FSS_suave`: coerência espacial em janelas de 1, 3 e 5 células;
- `L_gradiente`: preservação de bordas e gradientes de precipitação.

O RPS é medido como métrica auxiliar e pode ser ativado em experimento separado.
O cálculo da loss é mantido em FP32 mesmo quando a convolução usa BF16/FP16.

## 9. Divisão temporal

O protocolo usa nove dobras rolling-origin. A configuração principal é:

- treinamento da dobra 8: 1960–2014;
- validação: 2015–2019;
- calibração reservada: 2020–2021;
- teste cego: 2022–2025;
- embargo de 73 dias nas extremidades dos splits.

Os baselines de persistência e climatologia recebem exatamente as mesmas datas,
região, máscaras e células válidas. O teste cego só é aberto depois de congelar
arquitetura e hiperparâmetros.

## 10. Treinamento

1. Ler `.env` e validar o caminho Zarr.
2. Conferir o inventário de ERA5/ORAS5.
3. Conferir o registro de LSM, orografia e geometria oficial da RMR já incluídas.
4. Validar as máscaras e pesos de avaliação já congelados localmente.
5. Calcular normalização apenas sobre o treinamento da dobra.
6. Montar janelas causais e amostrar anos/dias de forma estratificada.
7. Executar forward, loss, backward e acumulação de gradiente.
8. Aplicar clipping, `AdamW`, scheduler e atualização EMA.
9. Validar ao fim de cada época e salvar o melhor checkpoint.
10. Parar cedo se a métrica monitorada não melhorar.

O checkpoint salva pesos crus, pesos EMA, estado do AdamW, scheduler, scaler,
estado aleatório, configuração completa, hashes de inventário/máscaras/stats e
contador de early stopping. A retomada ocorre somente em fronteira de época.

## 11. Validação e teste

Na validação, o modelo fica em `eval()`, dropout é desligado e a métrica é
agregada por todos os pixels/dias, não pela média simples dos batches. São
comparados modelo, persistência e climatologia no mesmo conjunto.

No teste cego, não se recalibram limiares, pesos ou hiperparâmetros. O relatório
separa resultados por lead, limiar, região e classe e grava JSON em `runs/logs`.
A validação histórica usa p*=0,5; somente avaliações posteriores a 2021 usam
varredura p* em 2020–2021. Não se ajusta p* aos próprios rótulos do teste cego.

## 12. Métricas

### Chuva contínua e probabilística

- MAE e RMSE do acumulado em mm;
- CRPS empírico das amostras da distribuição;
- Brier Score, Brier Skill Score e confiabilidade;
- RPS e RPSS para as seis classes.

### Eventos de chuva

- CSI, ETS, POD, FAR e frequency bias;
- FSS em janelas de 1, 3 e 5 células;
- métricas para 1, 10, 20, 50 e 100 mm;
- diferenças contra persistência e climatologia.

### Classificação

- matriz de confusão C0–C5;
- accuracy global;
- balanced accuracy;
- precisão, recall e F1 por classe;
- macro-F1 e suporte por classe.

Métricas sem eventos suficientes são marcadas como `N/E` ou `null`, nunca como
zero. A análise deve incluir intervalos de incerteza por blocos temporais antes
de qualquer conclusão operacional.

## 13. Resultados esperados

O resultado esperado é uma previsão probabilística espacialmente coerente, com
degradação gradual de desempenho entre D0 e D+8, calibração verificável e
comparação transparente com persistência e climatologia. O painel deve mostrar:

- perda de treino e validação por época;
- melhor época e lead monitorado;
- métricas por lead e limiar;
- desempenho da RMR e do domínio regional;
- matriz de confusão e distribuição das classes;
- uso de memória, duração e número de batches;
- identificação dos pesos e do ambiente que produziu o resultado.

Não é válido prometer previamente “90% de acerto”. Accuracy pode parecer alta
se a classe seca dominar; por isso CSI, FSS, Brier, CRPS, balanced accuracy e
comparação com baselines são indispensáveis. Somente um teste cego completo no
cluster pode estabelecer se a rede tem habilidade suficiente para uso
operacional.

## 14. Comando de execução

Depois de transferir, siga os blocos de `PASSOS.md`. O lançador conclui a
normalização pendente antes de iniciar treino/avaliação:

```bash
python -B -u scripts/run_cluster.py --run-name experimento01 --fold 8 --epochs 100
```

O painel impresso ao final detalha a configuração efetivamente executada; os
resultados persistentes ficam em `runs/logs/` e os pesos em
`runs/checkpoints/experimento01/`.

## 15. Quantidade de camadas e desenho da rede

Na configuração padrão com os sete canais estáticos incluídos, a contagem
verificada diretamente no modelo em 09/09/2026 é:

| Componente | Quantidade |
|---|---:|
| Parâmetros treináveis | 64.306.059 |
| Módulos `Conv2d` explícitos | 64 |
| Blocos residuais | 15 |
| ConvLSTM | 4 — três rápidos e um lento |
| Blocos do processador latente | 6 |
| Convoluções oceânicas mascaradas | 4 |
| Módulos de atenção multi-cabeça | 8 |
| Camadas `Linear` explícitas | 15 |
| Camadas `GroupNorm` | 43 |

Os 64 módulos convolucionais não significam 64 etapas sequenciais simples: há
convoluções paralelas nos skips, no ramo oceânico, no grafo e na cabeça de cada
lead. Por isso, a forma mais correta de descrever a profundidade é por blocos:

```text
ERA5 + estáticos + calendário
              │
              ▼
      Stem: Conv + GN + SiLU + residual
              │
              ▼
 E1: Down Conv(stride 2) + 2 residuais ─────────────┐
 E2: Down Conv(stride 2) + 2 residuais + ConvLSTM ──┤
 E3: Down Conv(stride 2) + 2 residuais + ConvLSTM ──┤──► Gargalo 16×31×384
 E4: Down Conv(stride 2) + 2 residuais + ConvLSTM ──┘          │
                                                              │
 ORAS5 ─► 4 MaskedConv ─► atenção temporal ─► FiLM + cross-attention
                                                              │
 Histórico lento ─► 2 Conv(stride 4) ─► ConvLSTM ────────────┤
                                                              ▼
                 6 blocos de grafo latente
          (convolução local + atenção global + FFN)
                                                              │
                                                              ▼
      Decoder U-Net: 4 upsample bilinear + 4 merges residuais
                                                              │
                                                              ▼
        Recorte regional 41×25 + cabeça multi-horizonte
                                                              │
                                                              ▼
      D0 … D+8: Sigmoid + Softmax + Softplus por pixel
```

As dimensões espaciais principais são:

```text
241×481 → 121×241 → 61×121 → 31×61 → 16×31
16×31   → 31×61 → 61×121 → 121×241 → 241×481
                                              └─ recorte 41×25
```

O desenho mostra o caminho principal; cada skip da U-Net liga o estágio do
encoder ao estágio correspondente do decoder. O código é a fonte definitiva da
contagem, pois as ablações podem desligar o oceano, o grafo ou a recorrência e,
nesse caso, alteram a quantidade efetiva de módulos ativos.
