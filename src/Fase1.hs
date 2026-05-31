module Fase1 where

chunksOf :: Int -> [a] -> [[a]]
chunksOf _ [] = []
chunksOf n x | n <= 0 = [] | otherwise = iteração : chunksOf n resto
    where
        (iteração, resto) = splitAt n x

sigmoid :: Double -> Double
sigmoid x = 1 / (1 + exp (-x))

sigmoid' :: Double -> Double
sigmoid' x = x * (1 - x)

transpose :: [[a]] -> [[a]]
transpose [] = []
transpose ([] : _) = []
transpose x = map head x : transpose xs
    where
        xs = map tail x

multMatrix :: [[Double]] -> [Double] -> [Double]
multMatrix m v = map (sum . zipWith (*) v) m 

somaVectorial :: [Double] -> [Double] -> [Double]

somaVectorial = zipWith (+) 

-- Agora com compreensão de listas 

chunksOf' :: Int -> [a] -> [[a]]
chunksOf' n x = [take n (drop i x) | i <- [0,n..length x - 1]]

transpose' :: [[a]] -> [[a]]
transpose' x = [[row !! i | row <- x] | i <- [0..length x - 1]]

multMatrix' :: [[Double]] -> [Double] -> [Double]
multMatrix' m v = [sum (zipWith (*) row v) | row <- m]

somaVectorial' :: [Double] -> [Double] -> [Double]
somaVectorial' x y= [element1 + element2 | (element1, element2) <- zip x y]
