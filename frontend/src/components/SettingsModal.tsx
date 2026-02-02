import React, { useState } from 'react';
import * as Lucide from 'lucide-react';
import { motion, AnimatePresence } from 'framer-motion';

interface SettingsModalProps {
    isOpen: boolean;
    onClose: () => void;
    settings: {
        alpha: number;
        topK: number;
        rerankThreshold: number;
        tavilyKey: string;
        theme: 'glass' | 'modern' | 'minimal';
    };
    onSave: (newSettings: any) => void;
}

interface InfoTooltipProps {
    title: string;
    content: string;
}

const InfoTooltip: React.FC<InfoTooltipProps> = ({ title, content }) => {
    const [isVisible, setIsVisible] = useState(false);

    return (
        <div className="relative inline-flex ml-1.5 align-middle">
            <button
                onMouseEnter={() => setIsVisible(true)}
                onMouseLeave={() => setIsVisible(false)}
                className="text-zinc-500 hover:text-indigo-400 transition-colors"
                type="button"
            >
                <Lucide.Info size={11} />
            </button>
            <AnimatePresence>
                {isVisible && (
                    <motion.div
                        initial={{ opacity: 0, y: 10, scale: 0.95 }}
                        animate={{ opacity: 1, y: 0, scale: 1 }}
                        exit={{ opacity: 0, y: 10, scale: 0.95 }}
                        className="absolute bottom-full left-1/2 -translate-x-1/2 mb-2 w-48 p-3 bg-zinc-900/95 backdrop-blur-xl border border-white/10 rounded-xl shadow-2xl z-[110] pointer-events-none"
                    >
                        <div className="text-[10px] font-bold text-indigo-400 uppercase tracking-wider mb-1">{title}</div>
                        <div className="text-[11px] text-zinc-300 leading-relaxed font-normal normal-case">{content}</div>
                        <div className="absolute top-full left-1/2 -translate-x-1/2 -mt-1 border-8 border-transparent border-t-zinc-900/95" />
                    </motion.div>
                )}
            </AnimatePresence>
        </div>
    );
};

export const SettingsModal: React.FC<SettingsModalProps> = ({ isOpen, onClose, settings, onSave }) => {
    const [localSettings, setLocalSettings] = useState(settings);

    if (!isOpen) return null;

    return (
        <AnimatePresence>
            <motion.div
                initial={{ opacity: 0 }}
                animate={{ opacity: 1 }}
                exit={{ opacity: 0 }}
                className="fixed inset-0 z-[100] bg-black/80 backdrop-blur-md flex items-center justify-center p-4"
                onClick={onClose}
            >
                <motion.div
                    initial={{ scale: 0.95, y: 20, opacity: 0 }}
                    animate={{ scale: 1, y: 0, opacity: 1 }}
                    exit={{ scale: 0.95, y: 20, opacity: 0 }}
                    className="bg-zinc-950 border border-white/10 rounded-3xl w-full max-w-md overflow-hidden shadow-[0_0_50px_rgba(79,70,229,0.1)]"
                    onClick={e => e.stopPropagation()}
                >
                    <div className="p-6 border-b border-white/5 flex items-center justify-between">
                        <div className="flex items-center space-x-3">
                            <div className="w-8 h-8 bg-indigo-500/10 rounded-lg flex items-center justify-center text-indigo-400">
                                <Lucide.Settings size={18} />
                            </div>
                            <h3 className="font-bold text-lg text-white tracking-tight">System Settings</h3>
                        </div>
                        <button onClick={onClose} className="p-2 hover:bg-white/5 rounded-full text-zinc-500 transition-colors">
                            <Lucide.X size={20} />
                        </button>
                    </div>

                    <div className="p-6 space-y-8">
                        {/* RAG Engine Section */}
                        <div className="space-y-4">
                            <div className="flex items-center space-x-2 text-[10px] font-bold text-zinc-500 uppercase tracking-[0.2em]">
                                <Lucide.Cpu size={12} />
                                <span>RAG Engine Tuning</span>
                            </div>

                            <div className="space-y-6">
                                <div>
                                    <div className="flex items-center mb-2">
                                        <label className="text-xs font-medium text-zinc-300">Hybrid Alpha (Semantic Mix)</label>
                                        <InfoTooltip
                                            title="Alpha Balance"
                                            content="Controls the mix between Vector Search (semantic meaning) and Keyword Search (exact words). 0.5 is a balanced hybrid."
                                        />
                                        <div className="ml-auto text-xs font-bold text-indigo-400">{localSettings.alpha.toFixed(2)}</div>
                                    </div>
                                    <input
                                        type="range" min="0" max="1" step="0.05"
                                        value={localSettings.alpha}
                                        onChange={(e) => setLocalSettings({ ...localSettings, alpha: parseFloat(e.target.value) })}
                                        className="w-full accent-indigo-500 bg-zinc-800 rounded-lg h-1.5 appearance-none cursor-pointer"
                                    />
                                    <div className="flex justify-between mt-1 text-[8px] font-bold text-zinc-600 uppercase tracking-tighter">
                                        <span>Sparse (BM25)</span>
                                        <span>Dense (Vector)</span>
                                    </div>
                                </div>

                                <div className="grid grid-cols-2 gap-4">
                                    <div>
                                        <div className="flex items-center mb-2">
                                            <label className="text-[10px] font-bold text-zinc-500 uppercase">Top-K Depth</label>
                                            <InfoTooltip
                                                title="Retrieval Depth"
                                                content="How many document fragments to consider. Higher values give more context but can introduce noise."
                                            />
                                        </div>
                                        <input
                                            type="number"
                                            min="1"
                                            max="100"
                                            step="1"
                                            value={localSettings.topK}
                                            onChange={(e) => setLocalSettings({ ...localSettings, topK: Math.max(1, Math.min(100, parseInt(e.target.value) || 1)) })}
                                            className="w-full bg-zinc-950 border border-white/5 rounded-xl px-3 py-2 text-sm text-white focus:border-indigo-500/50 outline-none transition-colors"
                                        />
                                    </div>
                                    <div>
                                        <div className="flex items-center mb-2">
                                            <label className="text-[10px] font-bold text-zinc-500 uppercase">Min Threshold</label>
                                            <InfoTooltip
                                                title="Similarity Cutoff"
                                                content="The minimum confidence score required for a fragment to be used. 0.0 allows everything; 0.8 is very strict."
                                            />
                                        </div>
                                        <input
                                            type="number"
                                            min="0"
                                            max="1"
                                            step="0.01"
                                            value={localSettings.rerankThreshold}
                                            onChange={(e) => setLocalSettings({ ...localSettings, rerankThreshold: Math.max(0, Math.min(1, parseFloat(e.target.value) || 0)) })}
                                            className="w-full bg-zinc-950 border border-white/5 rounded-xl px-3 py-2 text-sm text-white focus:border-indigo-500/50 outline-none transition-colors"
                                        />
                                    </div>
                                </div>
                            </div>
                        </div>

                        {/* API Access Section */}
                        <div className="space-y-4 pt-4 border-t border-white/5">
                            <div className="flex items-center space-x-2 text-[10px] font-bold text-zinc-500 uppercase tracking-[0.2em]">
                                <Lucide.Key size={12} />
                                <span>External Intelligence</span>
                            </div>
                            <div>
                                <label className="block text-[10px] font-bold text-zinc-500 uppercase mb-2">Tavily API Key (For Web Search)</label>
                                <div className="relative">
                                    <input
                                        type="password"
                                        placeholder="tvly-..."
                                        value={localSettings.tavilyKey}
                                        onChange={(e) => setLocalSettings({ ...localSettings, tavilyKey: e.target.value })}
                                        className="w-full bg-zinc-900 border border-white/5 rounded-xl px-3 py-2.5 text-sm text-white focus:border-indigo-500/50 outline-none transition-colors pl-10"
                                    />
                                    <Lucide.Globe size={14} className="absolute left-3.5 top-1/2 -translate-y-1/2 text-zinc-600" />
                                </div>
                            </div>
                        </div>

                        {/* Actions */}
                        <div className="pt-6 flex gap-3">
                            <button
                                onClick={onClose}
                                className="flex-1 px-4 py-2.5 rounded-xl bg-zinc-900 border border-white/5 text-zinc-400 text-sm font-bold hover:bg-zinc-800 transition-colors"
                            >
                                Cancel
                            </button>
                            <button
                                onClick={() => { onSave(localSettings); onClose(); }}
                                className="flex-[2] px-4 py-2.5 rounded-xl bg-indigo-600 text-white text-sm font-bold hover:bg-indigo-500 transition-all shadow-lg shadow-indigo-600/20 active:scale-[0.98]"
                            >
                                Save Changes
                            </button>
                        </div>
                    </div>
                </motion.div>
            </motion.div>
        </AnimatePresence>
    );
};
