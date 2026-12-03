# Sanity-check генерации (unsloth/Llama-3.2-1B-Instruct, greedy, 64 токенов)

## What is the capital of France? Answer in one sentence.

**bf16:**

> The capital of France is Paris.

**int4 g128:**

> The capital of France is Paris.

## Explain in two sentences what quantization of neural network weights is.

**bf16:**

> Quantization of neural network weights refers to the process of reducing the precision of floating-point numbers used to represent the weights and biases of a neural network, typically to reduce memory usage and computational complexity. This is often achieved by using a fixed-point or integer representation, such as 8-bit or 16-bit integers, to

**int4 g128:**

> Quantization of neural network weights is a technique used to reduce the precision of floating-point numbers in neural networks, which can lead to significant reductions in computation time and memory usage. By quantizing the weights to a lower precision (e.g., 8-bit or 16-bit), the network can be more efficiently trained and

## Write a Python function that returns the n-th Fibonacci number.

**bf16:**

> **Fibonacci Function in Python**
> ================================
> 
> Here's a simple and efficient function to calculate the n-th Fibonacci number in Python:
> 
> ```python
> def fibonacci(n):
>     """
>     Returns the n-th Fibonacci number.
> 
>     Args:
>         n (int): The position of the Fibonacci number to calculate.
> 
>     Returns:
> 

**int4 g128:**

> **Fibonacci Function in Python**
> =====================================
> 
> Here's a Python function that calculates the n-th Fibonacci number using recursion and memoization.
> 
> ```python
> def fibonacci(n, memo = {}):
>     """
>     Calculate the n-th Fibonacci number.
> 
>     Args:
>     n (int): The position of the Fibonacci number
