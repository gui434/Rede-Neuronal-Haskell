module Projecto where
-- Autores:
--   Autor 1: Francisco Moreira
--   Autor 2: Guilherme Santos

import System.Environment (getArgs)
import System.Random (randomRs, getStdGen)
import System.IO (writeFile)
import System.IO (hSetBuffering, BufferMode(..), stdout)
import Fase1
import Fase2
import Tests
import Test.QuickCheck

xorInputs :: [[Double]]
xorInputs = [[0,0], [0,1], [1,0], [1,1], [2,2], [2,3], [3,2], [3,3], [0.6,0.6], [0.6,0.4], [0.4,0.6], [0.4,0.4]]

xorOutputs :: [[Double]]
xorOutputs = [[0], [1], [1], [0], [0], [1], [1], [0], [0], [1], [1], [0]]

-- | Treina a rede durante n iterações, com uma taxa de aprendizagem e percorrendo os exemplos ciclicamente.
training :: Int -> Double -> ([[Double]], [[Double]]) -> Network -> Network
training epochs learningRate (inputs, expected) rede = foldl (\net (i, o) -> backPropagation learningRate i o net) rede (take epochs (cycle (zip inputs expected)))

-- | Treina a rede e guarda os pesos num ficheiro.
trainMode :: String -> IO ()
trainMode ficheiro = do
    gen <- getStdGen
    let randomWeights = randomRs (-1.0, 1.0) gen :: [Double]
        rede = buildNetwork 2 [4,1] randomWeights
        redeTreinada = training 100000 1.0 (xorInputs, xorOutputs) rede
        previsoes = map (\i -> last (forwardPass i redeTreinada)) xorInputs
    writeFile ficheiro (show (layers redeTreinada))
    putStrLn $ "Pesos guardados em " ++ ficheiro
    print previsoes
    putStrLn $ "MSE: " ++ show (msePredictions previsoes xorOutputs)

-- | Lê os pesos de um ficheiro, pede ao utilizador os inputs e mostra a previsão.
predictMode :: String -> IO ()
predictMode ficheiro = do
    hSetBuffering stdout NoBuffering
    conteudo <- readFile ficheiro
    let layersList = read conteudo :: [Layer]
        rede = Network { numEntries = 2, layers = layersList }
    putStr "Input 1: "
    x1 <- readLn :: IO Double
    putStr "Input 2: "
    x2 <- readLn :: IO Double
    let previsao = map round (last (forwardPass [x1,x2] rede)) :: [Int]
    putStrLn $ "Output: " ++ show previsao

-- | Executa os testes QuickCheck.
testMode :: IO ()
testMode = do
    putStrLn "A correr testes QuickCheck..."
    quickCheck prop_forwardPassTamanho
    quickCheck prop_mseSemprePositivo
    quickCheck prop_backpropPreservaEstrutura
    quickCheck prop_sigmoidRange
    quickCheck prop_msePositivo
    quickCheck prop_mseZero
    quickCheck prop_chunksOfPreserva
    putStrLn "Testes concluídos."

-- | Função principal que decide o modo de operação com base nos argumentos.
main :: IO ()
main = do
    args <- getArgs
    case args of
        ["--train", ficheiro] -> trainMode ficheiro
        ["--predict", ficheiro] -> predictMode ficheiro
        ["--test"] -> testMode
        _ -> putStrLn "Uso: --train <ficheiro> | --predict <ficheiro> | --test"
