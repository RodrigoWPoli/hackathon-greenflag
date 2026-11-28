# U-Net leve — segmentação de tumores

Implementação independente baseada na U-Net do projeto de feridas. O código original não foi modificado. Esta versão faz **somente segmentação binária**, sem classificação; data augmentation só com `--augment`.

## Arquitetura

Entrada `[B, 1, 256, 256]`; encoder com 16 → 32 → 64 → 128 canais, gargalo de 256 canais e decoder 128 → 64 → 32 → 16. Cada bloco usa duas convoluções 3×3 com ReLU; quatro max-poolings, convoluções transpostas e conexões de atalho. A saída `[B, 1, 256, 256]` contém logits. Sigmoid e limiar 0,5 são aplicados para obter a máscara na avaliação/inferência. São **1.940.817 parâmetros treináveis**. Por padrão, os pesos são inicializados do zero. É possível carregar um checkpoint da mesma arquitetura para iniciar outro treinamento.

## Dados

A pasta padrão é `datasets/`, na raiz do hackathon:

```text
datasets/
├── brainTumorDataPublic_1-766/*.mat
├── brainTumorDataPublic_767-1532/*.mat
├── brainTumorDataPublic_1533-2298/*.mat
├── brainTumorDataPublic_2299-3064/*.mat
├── cvind.mat
└── README 2024.txt
```

O carregador reúne as quatro subpastas e ignora `cvind.mat`, que não é uma imagem. Lê `cjdata.image`, `cjdata.tumorMask` e `cjdata.PID` via h5py (MATLAB v7.3/HDF5), transpondo imagem e máscara para a orientação de visualização usada em `scripts/view_mat.py`. As labels de tipo de tumor não entram no modelo.

Na base local foram encontradas 3.064 imagens de 233 pacientes: 3.049 de 512×512 e 15 de 256×256. As maiores são reduzidas a 256×256; as de 256×256 permanecem nessa resolução. A imagem usa interpolação bilinear com antialiasing e a máscara usa vizinho mais próximo. Para outros tamanhos, preserva-se a proporção, sem ampliar, e completa-se com zeros até 256×256. A intensidade é normalizada por imagem para [0,1] antes do padding; imagens constantes viram zeros. Máscaras precisam conter somente 0/1.

A divisão é aproximadamente 70%/15%/15% **por paciente**, com seed 42. Os 233 pacientes resultam em 163/35/35; as proporções por imagem podem diferir. Não se assume que os índices de `cvind.mat` garantam separação por paciente. O manifesto salvo registra cada caminho relativo e PID.

## Ambiente e execução

Compatível com Python 3.10 ou superior. Use o ambiente Conda existente, sem criar venv. Execute os comandos na raiz `hackathon-greenflag`:

```bash
conda activate unet
python -m unet.train --help
python -m unet.train --epochs 50 --batch-size 8 --output-dir unet/runs/baseline
```

As dependências deste componente estão em `unet/requirements.txt` (torch, numpy, h5py e Pillow). Caso falte alguma no ambiente, instale apenas o necessário; nenhum pacote é instalado automaticamente pelo código.

O dispositivo padrão é CUDA quando disponível, senão CPU. Use `--device cpu`, `--batch-size`, `--workers`, `--threads`, `--lr`, `--seed`, `--patience` e `--data-root` para configurar. O batch ideal depende da memória disponível. Sem `--augment`, o código não aplica transformações aleatórias às imagens.

Opções extras (desativadas por padrão; sem elas o comportamento é idêntico):

- `--augment`: flip horizontal aleatório + rotação de até ±10° em cada lote de treino, aplicados igualmente à imagem e à máscara (máscara com vizinho mais próximo). Validação e teste nunca são aumentados.
- `--cache`: lê e pré-processa cada fatia uma única vez e a mantém na RAM (~1,6 GB, ~12 s). Use com `--workers 0`. Amostras idênticas às sem cache.
- `--benchmark`: autoajuste dos kernels de convolução (cuDNN/MIOpen). Na GPU AMD Radeon 880M custa ~110 s na 1ª época e economiza ~2 s/época, então só compensa em treinos longos.

GPU AMD (ROCm): instale um PyTorch `+rocm` e o código usa a GPU como `cuda` sem mudanças. Medido na Radeon 880M (lote 8, 256×256): ~50 s/época, limitado pela GPU; lotes 16/32, bf16 e `channels_last` foram mais lentos.

O treinamento usa AdamW (lr 3e-4) e BCEWithLogitsLoss + Dice Loss, com pesos iguais. Até 50 épocas, com parada após 10 épocas sem melhora do Dice de validação (`--patience 0` desativa). Escolha uma pasta de saída vazia para cada execução.

### Novo treinamento a partir do melhor modelo

```bash
python -m unet.train \
  --init-checkpoint unet/runs/baseline/best.pt \
  --output-dir unet/runs/continuacao1 \
  --epochs 50 --batch-size 8 --seed 42
```

`--init-checkpoint` carrega somente os pesos, com verificação estrita da arquitetura. O otimizador AdamW, histórico, contador de épocas e parada antecipada começam novamente. `--epochs 50` representa até 50 novas épocas. Use `--lr` para definir a taxa de aprendizado deste novo treinamento. Sem essa opção, o treinamento começa do zero.

Mantenha a mesma base e a mesma `--seed` do treinamento anterior para preservar as partições por paciente. O script não reutiliza automaticamente o manifesto antigo: ele refaz a divisão pela base e seed informadas.

O caminho do checkpoint e a época de origem são registrados em `config.json`. Antes de atualizar os pesos, o modelo carregado é avaliado na validação; as métricas ficam em `initial_validation.json`, e esses pesos são salvos como `best.pt` da época 0. Assim, se nenhuma nova época melhorar o Dice de validação, o melhor modelo desta execução continua sendo o inicial. O checkpoint original permanece intacto. Isso inicializa um novo treinamento com pesos aprendidos; não retoma o estado anterior do otimizador.

Arquivos gerados:

- `config.json`: parâmetros e ambiente usado.
- `splits.json`: partições por paciente, reproduzíveis pela seed e pela mesma base.
- `history.json`: loss, Dice, IoU, segundos por época e pico de memória CUDA, quando disponível.
- `best.pt`: pesos da época com melhor Dice de validação e configuração.
- `test_metrics.json`: somente se executar com `--evaluate-test`, que avalia o melhor checkpoint ao final.

Dice e IoU são calculados por imagem e depois promediados. Máscara verdadeira e previsão ambas vazias recebem nota 1. A loss de Dice usa probabilidades; as métricas usam limiar 0,5. Use validação para tomar decisões e reserve o teste para a avaliação final. A seed fixa as divisões e os geradores, mas resultados numéricos podem variar entre dispositivos.

## Inferência

```bash
python -m unet.predict datasets/brainTumorDataPublic_1-766/2.mat \
  --checkpoint unet/runs/baseline/best.pt \
  --output-dir unet/predictions
```

A previsão usa somente `cjdata.image`, sem depender da máscara ou do PID. Quando `cjdata.tumorMask` está disponível, ela é carregada e preparada com a mesma transformação espacial apenas para comparação visual. Salva imagem preparada, máscara binária e sobreposição em PNG, além das probabilidades em `.npy`. Salva também `<id>_comparison.png`, com três painéis identificados: imagem, máscara original sobreposta em verde e previsão sobreposta em vermelho. Sem máscara original, a comparação é omitida e as demais saídas continuam disponíveis. Cada painel usa a resolução preparada de **256×256**, não a resolução original; a comparação inclui uma faixa com os títulos. O tempo informado é de uma execução de forward e transferência do resultado, sem aquecimento; não é um benchmark de latência.

## Verificação

```bash
python -m pytest unet/tests -q
```

Os testes cobrem orientação MATLAB, correspondência entre imagem e máscara, redução, padding, exclusão de metadados, ausência de vazamento por paciente, métricas e forward/backward com atualização de pesos. Antes de um treino longo, visualize imagens/máscaras e verifique o aprendizado em um pequeno subconjunto. Os diretórios de resultados são ignorados pelo Git.
