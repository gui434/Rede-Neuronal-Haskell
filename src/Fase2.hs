module Fase2 where

import Fase1
import System.Environment (getArgs)
import System.IO (writeFile)

data Layer = Layer {
    biases :: [Double], --Bias de cada neurônio
    weights :: [[Double]] --weights de cada ligação entre os neurônios
} deriving (Show, Read)

data Network = Network {
    numEntries :: Int,
    layers :: [Layer]
} deriving (Show, Read)

-- Constrói as camadas da rede a partir das dimensões e de uma lista linear de pesos.
-- Ex.: layersConstruction [2,3,1] [0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9]
--      cria 2 camadas: pesos 3x2 e 1x3, com bias inicial 0.0.
layersConstruction :: [Int] -> [Double] -> [Layer]
layersConstruction [_] _ = []
layersConstruction (n:m:rest) ws = Layer layerBiases layerWeights : layersConstruction (m:rest) remainingWeights
    where
        numWeights = n * m
        layerWeights = chunksOf n (take numWeights ws)
        layerBiases = replicate m 0.0
        remainingWeights = drop numWeights ws

-- Constrói a rede completa com número de entradas e respetivas camadas.
-- Ex.: buildNetwork 2 [3,1] pesos cria uma rede 2 -> 3 -> 1.
buildNetwork :: Int -> [Int] -> [Double] -> Network
buildNetwork numEntries layerss weights = Network {numEntries = numEntries, layers = layersConstruction (numEntries:layerss) weights}

-- Erro por neurônio de saída (output - expected).
-- Ex.: outputError [0,1] [0.2,0.8] == [0.2,-0.2]
outputError :: [Double] -> [Double] -> [Double]
outputError expected output = zipWith (-) output expected

-- Erro quadrático médio para uma previsão.
-- Ex.: mse [0,1] [0.2,0.8] == 0.04
mse :: [Double] -> [Double] -> Double
mse expected output = sum (map (^2) (outputError expected output)) / fromIntegral (length output)

-- Média de MSE sobre várias previsões.
-- Ex.: msePredictions [[0.2],[0.9]] [[0],[1]] == 0.025
msePredictions :: [[Double]] -> [[Double]] -> Double
msePredictions predictions expected = sum (zipWith mse expected predictions) / fromIntegral (length predictions)

-- Saída de uma camada: sigmoid(Wx + b).
-- Ex.: predictFormula [1,2] layer devolve as ativações da camada layer.
predictFormula :: [Double] -> Layer -> [Double]
predictFormula input layer = map sigmoid (somaVectorial (multMatrix (weights layer) input) (biases layer))

-- Lista de ativações da rede (inclui input como primeiro elemento).
-- Ex.: forwardPass [1,2] rede == [input, ativacaoCamada1, ..., output]
forwardPass :: [Double] -> Network -> [[Double]]
forwardPass input rede = scanl predictFormula input (layers rede)

-- Delta da camada de saída: (output - expected) * sigmoid'(output).
-- Ex.: deltaOutput [1] [0.8] == [-0.032]
deltaOutput :: [Double] -> [Double] -> [Double]
deltaOutput expected output = zipWith (*) (outputError expected output) (map sigmoid' output)

-- Delta de uma camada escondida a partir da camada seguinte.
-- Ex.: deltaHidden wNext deltaNext outAtual devolve o erro propagado para a camada atual.
deltaHidden :: [[Double]] -> [Double] -> [Double] -> [Double]
deltaHidden nextWeights nextDelta currentOutput = zipWith (*) (multMatrix (transpose nextWeights) nextDelta) (map sigmoid' currentOutput)

-- Gradiente dos pesos de uma camada (produto externo delta x input).
-- Ex.: gradientCalc [0.1,0.2] [1,3] == [[0.1,0.3],[0.2,0.6]]
gradientCalc :: [Double] -> [Double] -> [[Double]]
gradientCalc delta prevInput = [ [ d * i | i <- prevInput ] | d <- delta ]

-- Executa uma iteração de backpropagation e devolve a rede atualizada.
-- Ex.: backPropagation 0.1 input esperado rede ajusta pesos e biases de todas as camadas.
backPropagation :: Double -> [Double] -> [Double] -> Network -> Network
backPropagation learningRate input expected rede = rede { layers = newLayers }
    where
        outputs = forwardPass input rede
        delta1 = deltaOutput expected (last outputs)
        deltas = reverse $ computeDeltas (reverse (tail (layers rede))) delta1 (reverse (init (tail outputs)))
        newLayers = zipWith3 (updateLayer learningRate) (layers rede) deltas (init outputs)

-- Calcula os deltas de todas as camadas (da saída para trás).
-- Ex.: computeDeltas camadasReverso deltaSaida ativacoesReverso == [deltaOut, ..., deltaPrimeiraOculta]
computeDeltas :: [Layer] -> [Double] -> [[Double]] -> [[Double]]
computeDeltas [] deltaLast _ = [deltaLast]
computeDeltas (l:ls) deltaNext (a:as) = 
    deltaNext : computeDeltas ls (deltaHidden (weights l) deltaNext a) as

-- Atualiza uma camada com gradiente descendente.
-- Ex.: updateLayer 0.1 layer delta input devolve nova Layer com pesos e biases corrigidos.
updateLayer :: Double -> Layer -> [Double] -> [Double] -> Layer
updateLayer learningRate (Layer b w) delta input = Layer newB newW
  where
    -- Gradiente W = delta * input^T
    gradW = gradientCalc delta input
    newW  = zipWith (zipWith (\wij gij -> wij - learningRate * gij)) w gradW
    -- Gradiente b = delta
    newB  = zipWith (\bi di -> bi - learningRate * di) b delta
    


