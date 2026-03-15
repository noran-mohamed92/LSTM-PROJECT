#!/usr/bin/env python
# coding: utf-8

# In[1]:


import numpy as np


def sigmoid(x):
    return 1 / (1 + np.exp(-x))

W_f, W_hf, b_f = 0.5, 0.1, 0  # Forget gate [cite: 10]
W_i, W_hi, b_i = 0.6, 0.2, 0  # Input gate [cite: 11]
W_c, W_hc, b_c = 0.7, 0.3, 0  # Candidate cell state [cite: 12]
W_o, W_ho, b_o = 0.8, 0.4, 0  # Output gate [cite: 13]

W_y, b_y = 4, 0

h_prev = 0
C_prev = 0

inputs = [1, 2, 3, 4]

print(f"{'Step':<10} | {'Input':<6} | {'f_t':<8} | {'i_t':<8} | {'C_tilde':<8} | {'C_t':<8} | {'h_t':<8}")
print("-" * 75)

for t, x in enumerate(inputs, 1):
    f_t = sigmoid(W_f * x + W_hf * h_prev + b_f)
    
    i_t = sigmoid(W_i * x + W_hi * h_prev + b_i)
    
    C_tilde = np.tanh(W_c * x + W_hc * h_prev + b_c)
    
    C_t = (f_t * C_prev) + (i_t * C_tilde)
    
    o_t = sigmoid(W_o * x + W_ho * h_prev + b_o)
    
    h_t = o_t * np.tanh(C_t)
    
    print(f"t={t:<8} | {x:<6} | {f_t:.3f} | {i_t:.3f} | {C_tilde:.3f}   | {C_t:.3f} | {h_t:.3f}")
    
    h_prev = h_t
    C_prev = C_t

y_pred = W_y * h_prev + b_y
print("-" * 75)
print(f"Final Prediction (y_hat): {y_pred:.3f}")


# In[ ]:




