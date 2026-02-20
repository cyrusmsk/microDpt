import std.stdio : File, writeln;
import std.net.curl : download;
import std.file : exists;
import std.random : randomShuffle, uniform, uniform01, dice;
import std.string : strip;
import std.conv : to, text;
import std.algorithm : countUntil, map, maxElement, sort, uniq, min, max, sum;
import std.range : join, zip;
import std.array : array, appender, RefAppender;
import std.math : cos, PI, sqrt, mlog = log, mexp = exp;

enum n_layer = 1; //# number of layers
enum fileName = "data/input.txt";

class DataDownloader
{
    string[] docs;
    string url;

    this(string url)
    {
        this.url = url;
    }

    void downloadFile()
    {

        if (!fileName.exists)
        {
            download(this.url, fileName);
        }
        auto file = File(fileName);
        foreach (line; file.byLine())
            docs ~= line.strip.to!string;
        docs = docs.randomShuffle;
        writeln(i"num docs: $(docs.length)");
    }
}

class Tokenizer
{
    ulong vocabSize;
    string uchars;
    ulong BOS;

    this(string[] docs)
    {
        this.uchars = docs.join("").array.sort.uniq.array.to!string;
        this.BOS = uchars.length;
        this.vocabSize = uchars.length + 1UL;
        writeln(i"Vocabulary size: $(this.vocabSize)");
    }
}

class Value
{
    float data;
    float grad;
    Value[] children;
    float[] local_grads;

    this(float data, Value[] children = [], float[] local_grads = [])
    {
        this.data = data;
        this.grad = 0.0f;
        this.children = children;
        this.local_grads = local_grads;
    }

    Value log()
    {
        return new Value(
            mlog(this.data),
            [this],
            [1.0f / this.data]
        );
    }

    Value exp()
    {
        return new Value(
            mexp(this.data),
            [this],
            [mexp(this.data)]
        );
    }

    Value relu()
    {
        return new Value(
            max(0, this.data),
            [this],
            [(this.data > 0).to!float]
        );
    }

    // Unary minus (Python __neg__)
    Value opUnary(string op)() if (op == "-")
    {
        auto tmp = new Value(-1);
        return this * tmp;
    }

    // Addition (Python __add__)
    Value opBinary(string op)(Value other) if (op == "+")
    {
        return new Value(this.data + other.data, [this, other], [1, 1]);
    }

    Value opBinary(string op)(float other) if (op == "+")
    {
        auto tmp = new Value(other);
        return this + tmp;
    }

    // Right-hand addition (Python __radd__)
    Value opBinaryRight(string op)(Value other) if (op == "+")
    {
        return this + other;
    }

    Value opBinaryRight(string op)(float other) if (op == "+")
    {
        auto tmp = new Value(other);
        return this + tmp;
    }
    // Subtraction (Python __sub__)
    Value opBinary(string op)(Value other) if (op == "-")
    {
        return this + (-other);
    }

    Value opBinary(string op)(float other) if (op == "-")
    {
        return this + (-other);
    }

    // Right-hand subtraction (Python __rsub__)
    Value opBinaryRight(string op)(Value other) if (op == "-")
    {
        return other + (-this);
    }

    Value opBinaryRight(string op)(float other) if (op == "-")
    {
        return other + (-this);
    }

    // Multiplication (Python __mul__)
    Value opBinary(string op)(Value other) if (op == "*")
    {
        return new Value(
            this.data * other.data,
            [this, other],
            [other.data, this.data]
        );
    }

    Value opBinary(string op)(float other) if (op == "*")
    {
        auto tmp = new Value(other);
        return this * tmp;
    }

    // Right-hand multiplication (Python __rmul__)
    Value opBinaryRight(string op)(float other) if (op == "*")
    {
        auto tmp = new Value(other);
        return this * tmp;
    }

    // Division (Python __truediv__)
    Value opBinary(string op)(Value other) if (op == "/")
    {
        return this * other ^^ (-1);
    }

    Value opBinary(string op)(float other) if (op == "/")
    {
        return this * other ^^ (-1);
    }

    //// Right-hand division (Python __rtruediv__)
    Value opBinaryRight(string op)(Value other) if (op == "/")
    {
        return other * this ^^ (-1);
    }

    Value opBinaryRight(string op)(float other) if (op == "/")
    {
        return other * this ^^ (-1);
    }

    // Power (Python __pow__)
    Value opBinary(string op)(float other) if (op == "^^")
    {
        return new Value(
            this.data ^^ other,
            [this],
            [other * this.data ^^ (other - 1)]
        );
    }

    void backward()
    {
        Value[] topo;
        auto appTopo = appender(&topo);
        bool[Value] visited;
        void buildTopo(Value v)
        {
            auto p = v in visited;
            if (p is null)
            {
                visited[v] = true;
                foreach (child; v.children)
                    buildTopo(child);
                appTopo ~= v;
            }
        }

        buildTopo(this);
        this.grad = 1.0;
        foreach_reverse (ref v; topo)
            foreach (ref tup; zip(v.children, v.local_grads))
                (tup[0]).grad += tup[1] * v.grad;
    }
}

unittest
{
    auto a = new Value(2.0f);
    auto b = new Value(3.0f);

    auto c = a * b;
    auto L = c + a;
    L.backward();
    assert((a.grad).to!int == 4);
    assert((b.grad).to!int == 2);
}

Value[] linear(Value[] x, Value[][] w)
{
    Value[] res = new Value[](w.length);
    foreach (i, wo; w)
    {
        Value tmp = new Value(0.0f);
        foreach (tup; zip(wo, x))
            tmp = tmp + tup[0] * tup[1];
        res[i] = tmp;
    }
    return res;
}

Value[] softmax(Value[] logits)
{
    auto max_val = maxElement(logits.map!(e => e.data));
    auto exps = logits.map!(e => (e - max_val).exp()).array;
    Value total = new Value(0.0f);
    foreach (e; exps)
        total = total + e;

    Value[] res;
    foreach (e; exps)
        res ~= e / total;
    return res;
}

Value[] rmsnorm(Value[] x)
{
    Value ms = new Value(0.0f);
    foreach (xi; x)
    {
        ms = ms + xi * xi;
    }
    ms = ms / x.length;
    auto scale = (ms + 1e-5) ^^ (-0.5);
    auto result = x.map!(xi => xi * scale).array;
    return result;
}

void main()
{
    enum url = "https://raw.githubusercontent.com/karpathy/makemore/refs/heads/master/names.txt";
    auto dd = new DataDownloader(url);
    dd.downloadFile();

    auto tkn = new Tokenizer(dd.docs);

    // Parametera
    int n_embd = 16; //# embedding dimension
    int n_head = 4; //# number of attention heads
    int block_size = 16; //# maximum sequence length
    int head_dim = n_embd / n_head;

    float gaussian(float mean = 0.0f, float std = 1.0f)
    {
        auto u1 = uniform01();
        auto u2 = uniform01();
        auto z0 = sqrt(-2.0f * mlog(u1)) * cos(2 * PI * u2);
        return z0 * std + mean;
    }

    alias Matrix = Value[][];
    alias App = RefAppender!(Matrix);
    Matrix matrix(ulong nout, ulong nin, double std = 0.08)
    {
        Matrix mat;
        mat.length = nout;
        foreach (i; 0 .. nout)
        {
            Value[] row;
            row.length = nin;
            foreach (j; 0 .. nin)
            {
                row[j] = new Value(gaussian(0, std));
            }
            mat[i] = row;
        }
        return mat;
    }

    Matrix[string] state_dict;
    state_dict["wte"] = matrix(tkn.vocabSize, n_embd);
    state_dict["wpe"] = matrix(block_size, n_embd);
    state_dict["lm_head"] = matrix(tkn.vocabSize, n_embd);

    foreach (i; 0 .. n_layer)
    {
        state_dict[i"layer$(i).attn_wq".text] = matrix(n_embd, n_embd);
        state_dict[i"layer$(i).attn_wk".text] = matrix(n_embd, n_embd);
        state_dict[i"layer$(i).attn_wv".text] = matrix(n_embd, n_embd);
        state_dict[i"layer$(i).attn_wo".text] = matrix(n_embd, n_embd);
        state_dict[i"layer$(i).mlp_fc1".text] = matrix(4 * n_embd, n_embd);
        state_dict[i"layer$(i).mlp_fc2".text] = matrix(n_embd, 4 * n_embd);
    }

    Value[] params; //# flatten params into a single list[Value]
    foreach (mat; state_dict.byValue())
    {
        foreach (row; mat)
        {
            foreach (p; row)
            {
                params ~= p;
            }
        }
    }

    //# Define the model architecture: a stateless function mapping token sequence and parameters to logits over what comes next.
    //# Follow GPT-2, blessed among the GPTs, with minor differences: layernorm -> rmsnorm, no biases, GeLU -> ReLU

    Value[] gpt(ulong token_id, ulong pos_id, App[n_layer] keys, App[n_layer] values)
    {
        auto tok_emb = state_dict["wte"][token_id];
        auto pos_emb = state_dict["wpe"][pos_id];
        Value[] x = zip(tok_emb, pos_emb).array.map!(e => e[0] + e[1]).array;
        x = rmsnorm(x);

        foreach (li; 0 .. n_layer)
        {
            //# 1) Multi-head attention block
            auto x_residual = x;
            x = rmsnorm(x);
            auto q = linear(x, state_dict[i"layer$(li).attn_wq".text]);
            auto k = linear(x, state_dict[i"layer$(li).attn_wk".text]);
            auto v = linear(x, state_dict[i"layer$(li).attn_wv".text]);
            keys[li] ~= k;
            values[li] ~= v;
            Value[] x_attn;
            foreach (h; 0 .. n_head)
            {
                auto hs = h * head_dim;
                auto q_h = q[hs .. hs + head_dim];
                auto k_h = keys[li][].map!(ki => ki[hs .. hs + head_dim]).array;
                auto v_h = values[li][].map!(vi => vi[hs .. hs + head_dim]).array;
                Value[] attn_logits = new Value[](v_h.length);
                attn_logits[] = new Value(0.0f);
                foreach (t; 0 .. v_h.length)
                {
                    foreach (j; 0 .. head_dim)
                    {
                        attn_logits[t] = attn_logits[t] + q_h[j] * k_h[t][j];
                    }
                    attn_logits[t] = attn_logits[t] / head_dim ^^ 0.5;
                }
                auto attn_weights = softmax(attn_logits);
                auto head_out = new Value[](head_dim);
                foreach (j; 0 .. head_dim)
                {
                    head_out[j] = new Value(0.0f);
                    foreach (t; 0 .. v_h.length)
                        head_out[j] = head_out[j] + attn_weights[t] * v_h[t][j];
                }
                x_attn ~= head_out;
            }
            x = linear(x_attn, state_dict[i"layer$(li).attn_wo".text]);
            x = zip(x, x_residual).map!(tup => tup[0] + tup[1]).array;
            //# 2) MLP block
            x_residual = x;
            x = rmsnorm(x);
            x = linear(x, state_dict[i"layer$(li).mlp_fc1".text]);
            x = x.map!(xi => xi.relu()).array;
            x = linear(x, state_dict[i"layer$(li).mlp_fc2".text]);
            x = zip(x, x_residual).map!(tup => tup[0] + tup[1]).array;
        }
        return linear(x, state_dict["lm_head"]);
    }

    //# Let there be Adam, the blessed optimizer and its buffers
    float learning_rate = 0.0001f, beta1 = 0.85f, beta2 = 0.99f, eps_adam = 1e-8;
    float[] m = new float[](params.length);
    float[] v = new float[](params.length);
    m[] = 0.0f;
    v[] = 0.0f;

    long num_steps = 400L;
    ulong[] tokens;
    Matrix[n_layer] keys, values;
    App[n_layer] app_keys, app_values;

    foreach (k; 0 .. n_layer)
    {
        app_keys[k] = appender(&keys[k]);
        app_values[k] = appender(&values[k]);
    }

    writeln("Starting learning");
    foreach (step; 0 .. num_steps)
    {
        auto doc = dd.docs[step % dd.docs.length];
        tokens ~= tkn.BOS;
        foreach (ch; doc)
            tokens ~= tkn.uchars.countUntil(ch);
        tokens ~= tkn.BOS;
        auto n = min(block_size, tokens.length - 1L);
        foreach (k; 0 .. n_layer)
        {
            app_keys[k].clear;
            app_values[k].clear;
        }
        Value[] losses;
        foreach (pos_id; 0 .. n)
        {
            auto token_id = tokens[pos_id];
            auto target_id = tokens[pos_id + 1];
            auto logits = gpt(token_id, pos_id, app_keys, app_values);
            auto probs = softmax(logits);
            auto loss_t = -probs[target_id].log();
            losses ~= loss_t;
        }
        Value loss = new Value(0.0f);
        foreach (l; losses) //# final average loss over the document sequence. May yours be low.
        {
            loss = loss + l;
        }
        loss = loss / n;

        //# Backward the loss, calculating the gradients with respect to all model parameters.
        loss.backward();

        //# Adam optimizer update: update the model parameters based on the corresponding gradients.
        auto lr_t = learning_rate * (1 - step / num_steps); //# linear learning rate decay
        foreach (i, p; params)
        {
            m[i] = beta1 * m[i] + (1 - beta1) * p.grad;
            v[i] = beta2 * v[i] + (1 - beta2) * p.grad ^^ 2;
            auto m_hat = m[i] / (1 - beta1 ^^ (step + 1));
            auto v_hat = v[i] / (1 - beta2 ^^ (step + 1));
            p.data -= lr_t * m_hat / (v_hat ^^ 0.5 + eps_adam);
            p.grad = 0;
        }
        writeln(i"step $(step + 1) / $(num_steps) | loss $(loss.data)");
    }
    writeln("Learning finished\nStarting inference");
    foreach (sample_idx; 0 .. 10)
    {
        foreach (k; 0 .. n_layer)
        {
            app_keys[k].clear;
            app_values[k].clear;
        }
        auto token_id = tkn.BOS;
        string sample;
        foreach (pos_id; 0 .. block_size)
        {
            auto logits = gpt(token_id, pos_id, app_keys, app_values);
            logits = logits.map!(l => l / 0.99f).array;
            auto probs = softmax(logits);
            auto weights = probs.map!(p => p.data).array;
            token_id = dice(weights);
            if (token_id == tkn.BOS)
                break;
            sample ~= tkn.uchars[token_id];
        }
        writeln(i"sample $(sample_idx + 1): $(sample)");
    }
}
