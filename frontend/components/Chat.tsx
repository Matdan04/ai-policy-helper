'use client';
import React from 'react';
import { apiAsk } from '@/lib/api';

type Citation = { title: string; section?: string };
type Chunk = { title: string; section?: string; text: string };
type Message = { role: 'user' | 'assistant'; content: string; citations?: Citation[]; chunks?: Chunk[] };

export default function Chat() {
  const [messages, setMessages] = React.useState<Message[]>([]);
  const [q, setQ] = React.useState('');
  const [loading, setLoading] = React.useState(false);
  const [expandedKey, setExpandedKey] = React.useState<string | null>(null);

  const send = async () => {
    if (!q.trim()) return;
    const my: Message = { role: 'user', content: q };
    setMessages(m => [...m, my]);
    setLoading(true);
    try {
      const res = await apiAsk(q);
      const ai: Message = {
        role: 'assistant',
        content: res.answer,
        citations: res.citations,
        chunks: res.chunks,
      };
      setMessages(m => [...m, ai]);
    } catch (e: any) {
      setMessages(m => [...m, { role: 'assistant', content: 'Error: ' + e.message }]);
    } finally {
      setLoading(false);
      setQ('');
    }
  };

  return (
    <div className="card">
      <h2>Chat</h2>
      <div
        style={{
          maxHeight: 320,
          overflowY: 'auto',
          padding: 8,
          border: '1px solid #eee',
          borderRadius: 8,
          marginBottom: 12,
        }}
      >
        {messages.map((m, i) => (
          <div key={i} style={{ margin: '8px 0' }}>
            <div style={{ fontSize: 12, color: '#666' }}>{m.role === 'user' ? 'You' : 'Assistant'}</div>
            <div style={{ whiteSpace: 'pre-wrap' }}>{m.content}</div>
            {m.citations && m.citations.length > 0 && (
              <div style={{ marginTop: 6, display: 'flex', flexWrap: 'wrap', gap: 4 }}>
                {m.citations.map((c, idx) => {
                  const key = `${i}-${idx}`;
                  const isOpen = expandedKey === key;
                  const relatedChunks = (m.chunks || []).filter(
                    ch => ch.title === c.title && ch.section === c.section,
                  );
                  return (
                    <div key={idx} style={{ display: 'inline-block' }}>
                      <button
                        type="button"
                        className="badge"
                        title={c.section || ''}
                        style={{ cursor: 'pointer', border: 'none', background: 'transparent' }}
                        onClick={() => setExpandedKey(isOpen ? null : key)}
                      >
                        {c.title}
                        {c.section ? ` · ${c.section}` : ''}
                      </button>
                      {isOpen &&
                        relatedChunks.map((ch, ridx) => (
                          <div key={ridx} className="card" style={{ marginTop: 4 }}>
                            <div style={{ fontWeight: 600, fontSize: 12 }}>
                              {ch.title}
                              {ch.section ? ` · ${ch.section}` : ''}
                            </div>
                            <div style={{ whiteSpace: 'pre-wrap', fontSize: 13 }}>{ch.text}</div>
                          </div>
                        ))}
                    </div>
                  );
                })}
              </div>
            )}
          </div>
        ))}
      </div>
      <div style={{ display: 'flex', gap: 8 }}>
        <input
          placeholder="Ask about policy or products..."
          value={q}
          onChange={e => setQ(e.target.value)}
          style={{ flex: 1, padding: 10, borderRadius: 8, border: '1px solid #ddd' }}
          onKeyDown={e => {
            if (e.key === 'Enter') send();
          }}
        />
        <button
          onClick={send}
          disabled={loading}
          style={{
            padding: '10px 14px',
            borderRadius: 8,
            border: '1px solid #111',
            background: '#111',
            color: '#fff',
          }}
        >
          {loading ? 'Thinking...' : 'Send'}
        </button>
      </div>
    </div>
  );
}
