# Projeto Haskell

Projeto em Haskell para construir, treinar e testar uma rede neuronal simples.

## Estrutura

- `src/Fase1.hs`: funcoes auxiliares, como `chunksOf`, `sigmoid`, `transpose`, multiplicacao de matriz por vetor e soma vetorial.
- `src/Fase2.hs`: tipos `Layer` e `Network`, construcao da rede, `forwardPass`, calculo de erro e `backPropagation`.
- `src/Tests.hs`: propriedades QuickCheck usadas pelo modo de teste.
- `src/Projecto.hs`: programa principal com modos de treino, previsao e teste.
- `src/ex.hs`: exemplos auxiliares de utilizacao em Haskell.
- `bin/Projecto`: executavel compilado.
- `bin/example_Network.txt`: exemplo de rede treinada.

## Requisitos

- GHC
- Pacote `random`
- Pacote `QuickCheck`

Neste ambiente, a compilacao deve usar a flag `-dynamic`.

## Compilar

```bash
ghc -dynamic -package random -package QuickCheck -isrc -main-is Projecto.main src/Projecto.hs -o bin/Projecto
```

Isto gera o executavel `bin/Projecto`.

## Utilizacao

### Treinar a rede

```bash
./bin/Projecto --train bin/example_Network.txt
```

O programa treina a rede com os dados XOR, guarda a rede treinada no ficheiro indicado e mostra as previsoes e o MSE.

### Executar testes

```bash
./bin/Projecto --test
```

Este modo executa as propriedades QuickCheck definidas em `src/Tests.hs`.

### Previsao

```bash
./bin/Projecto --predict bin/example_Network.txt
```

O modo de previsao ainda nao esta implementado.

## Comandos uteis

Validar os tipos sem gerar executavel:

```bash
ghc -dynamic -package random -package QuickCheck -isrc -main-is Projecto.main -fno-code src/Projecto.hs
```

Compilar com avisos:

```bash
ghc -dynamic -package random -package QuickCheck -Wall -isrc -main-is Projecto.main src/Projecto.hs -o bin/Projecto
```
