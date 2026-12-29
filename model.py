"""
Neural Networks From Scratch: Forward and Backward

Assembled from your step-by-step solutions.
"""

import numpy as np

# Step 1 - numerical_gradient
def numerical_gradient(f, x, eps=1e-5):
    grad = np.zeros_like(x, dtype = float)

    for idx in np.ndindex(x.shape):
        e = np.zeros_like(x, dtype = float)
        e[idx] = eps
        grad[idx] = (f(x + e) - f(x - e)) / (2.0 * eps)

    return grad

# Step 2 - gradient_check
def gradient_check(analytic_grad, numeric_grad, tol=1e-5):
    denom = np.maximum(analytic_grad,np.maximum(numeric_grad,tol))
    return (np.abs(
        np.asarray(numeric_grad) - 
        np.asarray(analytic_grad)
        )/denom).max()

# Step 3 - make_dense
def make_dense(in_dim, out_dim, weight_init_fn):
    """Create a fully connected layer.

    Inputs:
      in_dim: int, input feature size
      out_dim: int, output feature size
      weight_init_fn: callable(in_dim, out_dim) -> (W, b)

    Returns layer dict with keys:
      params: {'W': (in_dim, out_dim), 'b': (out_dim,)}
      forward(x) -> (y, cache) with y shape (batch, out_dim)
      backward(dout, cache) -> (dx, grads) with grads {'W', 'b'}
        Analytic dx/dW/db must match numerical_gradient via gradient_check.
    """
    W, b = weight_init_fn(in_dim, out_dim)

    def forward(x):
        y = x @ W + b
        cache = {'W':W, 'x': x}
        return y, cache 

    def backward(dout, cache):
        dx = dout @ cache['W'].T 
        dW = cache['x'].T @ dout
        db = np.sum(dout,axis = 0)
      
        return dx, {
        'W':dW,
        'b':db,
      }

    return {
      'params':{
      'W':W, 
      'b':b,
      },
      'forward':forward,
      'backward':backward,
    }

# Step 4 - make_activation
def make_activation(kind='relu'):
    """Create a genuinely nonlinear elementwise activation layer.

    Args:
        kind: str nonlinearity name. Default 'relu' must implement ReLU
              (zero negatives, pass non-negatives). Other kinds optional.

    Returns:
        Layer dict with:
          forward(x) -> (y, cache)
            x, y: np.ndarray shape (batch, dim)
          backward(dout, cache) -> (dx, {})
            dout, dx: np.ndarray shape (batch, dim)
            param grad dict is always empty (no learnable params)

    Must be elementwise and non-affine; analytic dx must match
    numerical_gradient / gradient_check.
    """

    def forward(x, kind=kind):
        if kind == 'relu':
          y = x.clip(0)
          cache = {'x': x}
        elif kind == 'tanh':
          y = np.tanh(x)
          cache = {'x': x, 'y': y}
        elif kind == 'sigmoid':
          y = 1 / (1 + np.exp(-x))
          cache = {'x': x, 'y': y}
        return y, cache

    def backward(dout, cache, kind=kind):
        if kind == 'relu':
          dx = np.where(cache['x'] > 0, dout, 0)
        elif kind == 'tanh':
          dx = 1 - cache['y']**2
        elif kind == 'sigmoid':
          dx = cache['y'] * (1 - cache['y'])
        return dx, {}

    if kind in ('relu','tanh','sigmoid'):
      return {
        'params':{},
        'forward':lambda x: forward(x, kind = kind),
        'backward':lambda dout, cache: backward(dout, cache, kind = kind),
      }
    else:
      raise ValueError(f"Unsupported activation: {kind}")

# Step 5 - initialize_weights
def initialize_weights(in_dim, out_dim, scheme='he'):
    """Return (W, b) for a dense layer.

    Inputs:
      in_dim: int fan-in
      out_dim: int fan-out
      scheme: str initialization family (default 'he')

    Returns:
      W: np.ndarray shape (in_dim, out_dim), finite, symmetry-breaking,
         scale stable with depth (fan-in dependent)
      b: np.ndarray shape (out_dim,), near zero
    """
    sigma = (2/(in_dim))**0.5
    W = np.random.normal(0, sigma, (in_dim, out_dim))
    b = np.random.normal(0, 1e-5, (out_dim, ))

    return W, b

# Step 6 - make_loss
def make_loss(kind='cross_entropy'):
    """Return a classification loss_fn(logits, labels) -> (loss, d_logits).

    Inputs to loss_fn:
      logits: (batch, C) float array of raw class scores
      labels: (batch,) int array of class indices in [0, C)
    Outputs:
      loss: Python float, mean scalar loss over the batch (finite)
      d_logits: (batch, C) gradient of loss w.r.t. logits (finite)
    Must pass gradient_check, be minimized by confident correct predictions,
    and stay finite under saturated logits.
    """
    def softmax(x):
       res = np.exp(x) / np.exp(x).sum(axis=1, keepdims = True)
       return res
      
    def loss_fn(logits, labels):
      N, C = logits.shape
      Y = np.eye(C)[labels]
      x = logits - logits.max(axis=1,keepdims=True)
      pred = softmax(x)
      loss = (-Y * (x - np.log(np.exp(x).sum(axis=1, keepdims = True)))).sum(axis=1).mean(axis = 0)
      d_logits = (pred - Y) / N

      return (loss, d_logits)

    return loss_fn

# Step 7 - make_sequential
def make_sequential(layers):
    """Compose protocol-honoring layers into one sequential model.

    Inputs:
      layers: list of layer dicts, each with
        forward(x) -> (y, cache),
        backward(dout, cache) -> (dx, grads_dict),
        params: dict of ndarrays (possibly empty).

    Returns a dict with:
      forward(x) -> (y, caches)
        y: final activation after applying every layer in order
        caches: opaque structure needed by backward
      backward(dout, caches) -> (dx, grads_list)
        dx: gradient w.r.t. the original input x
        grads_list: list of length len(layers); grads_list[i] is the
          grads_dict from layers[i] ({} for param-free layers)
      params: aggregated live view of all layer params, length len(layers),
        same order as layers (so in-place updates affect the model)
    """
def make_sequential(layers):
    """Compose protocol-honoring layers into one sequential model."""

    def forward(x):
        caches = []

        for layer in layers:
            x, cache = layer['forward'](x)
            caches.append(cache)

        return x, caches

    def backward(dout, caches):
        grads_list = [{} for _ in layers]

        for i in reversed(range(len(layers))):
            dout, grads = layers[i]['backward'](dout, caches[i])
            grads_list[i] = grads

        return dout, grads_list

    return {
        'params': [layer['params'] for layer in layers],
        'forward': forward,
        'backward': backward,
    }

# Step 8 - forward_backward
def forward_backward(model, loss_fn, x, y):
    """Run one full forward-backward sweep on a batch.

    Inputs:
      model: sequential dict with 'forward', 'backward', 'params'
             model['forward'](x) -> (logits, caches)
             model['backward'](d_logits, caches) -> (dx, param_grads)
      loss_fn: callable (logits, y) -> (loss, d_logits)
      x: np.ndarray (batch, in_dim)
      y: np.ndarray (batch,) integer labels

    Returns:
      loss: float, scalar batch loss
      param_grads: nested np.ndarrays matching model['params'] layout
                   (gradients of loss w.r.t. every parameter)
    """
    logits, caches = model['forward'](x)
    loss, d_logits = loss_fn(logits, y)
    dx, param_grads = model['backward'](d_logits, caches)

    return loss, param_grads

# Step 9 - make_optimizer
def make_optimizer(params, lr=1e-2, kind='sgd'):
    """Build an optimizer that updates params in place.

    Inputs:
      params: arrays, possibly nested in lists/dicts (or dict of arrays) to optimize
      lr: float learning rate
      kind: str algorithm name (e.g. 'sgd')

    Returns:
      dict with key 'step'. step(grads) applies one in-place update
      using grads structured like params. Parameter shapes must stay
      unchanged. Repeated steps must reduce a simple convex objective
      within a modest fixed budget and keep values finite.
    """
    def update_inner(p, g):
      assert type(p) == type(g), f"params type {type(p)}, grads type {type(g)}"

      if type(p) == np.ndarray or type(p) == list:
        assert len(p) == len(g), f"params len {len(p)}, grads len {len(g)}"
        for i in range(len(p)):
          p[i] = update_inner(p[i],g[i])
        return p

      elif type(p) == dict:
        assert p.keys() == g.keys(), f"params keys {p.keys()}, grads keys {g.keys()}"
        for k, v in p.items():
          p[k] = update_inner(p[k],g[k])
        return p

      elif isinstance(p, (int, float)):
        return p - lr * g

      else:
        raise ValueError(f'unrecognized params type {type(p)}')
        

    def step(grads):
      update_inner(params, grads)

    return {
      'step': step,
    }

# Step 10 - train_step
def train_step(model, loss_fn, optimizer, x_batch, y_batch):
    """Perform one complete optimization step over a minibatch.

    Inputs:
      model: sequential model dict with 'forward', 'backward', and 'params'
      loss_fn: callable (logits, y) -> (loss, d_logits)
      optimizer: dict with 'step'(grads) applying in-place parameter updates
      x_batch: np.ndarray of shape (B, D)
      y_batch: np.ndarray of shape (B,) integer class labels

    Returns:
      loss: float, scalar batch loss evaluated BEFORE the parameter update.
      Model parameters are updated in place; shapes unchanged and values finite.
    """
    logits, caches = model['forward'](x_batch)
    loss, d_logits = loss_fn(logits, y_batch)
    dout, grads = model['backward'](d_logits, caches)
    optimizer['step'](grads)

    return loss

# Step 11 - train
def train(model, loss_fn, optimizer, x, y, epochs, batch_size, seed=0):
  
    """Run a deterministic minibatch training loop.

    Inputs:
      model: sequential model dict with 'forward', 'backward', 'params'
      loss_fn: callable (logits, y) -> (loss, d_logits)
      optimizer: dict with 'step'(grads) applying in-place parameter updates
      x: np.ndarray of shape (N, D) training features
      y: np.ndarray of shape (N,) integer class labels
      epochs: int, number of full passes over the data
      batch_size: int, minibatch size
      seed: int, RNG seed for deterministic shuffling / batching

    Returns:
      history: list[float] of length `epochs`; history[t] is the mean
      train_step loss over minibatches in epoch t.
      Model parameters are updated in place; shapes unchanged.
    """
    np.random.seed(seed)
    n = y.shape[0]
    history = []
    for e in range(epochs):
      batch_losses = []
      for batch in range((n-1) // batch_size + 1):
        x_batch = x[batch * batch_size: (batch+1)*batch_size]
        y_batch = y[batch * batch_size: (batch+1)*batch_size]
        loss = train_step(model, loss_fn, optimizer, x_batch, y_batch)
        batch_losses.append(loss)    
      history.append(np.mean(batch_losses))

    return history

# Step 12 - design_network (not yet solved)
# TODO: implement

# Step 13 - improve_generalization (not yet solved)
# TODO: implement

