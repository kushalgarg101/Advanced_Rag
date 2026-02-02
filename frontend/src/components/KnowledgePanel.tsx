import React, { useState, useEffect } from 'react';
import * as Lucide from 'lucide-react';
import { documentsApi, type Document } from '../services/api';
import { motion } from 'framer-motion';
import { clsx, type ClassValue } from 'clsx';
import { twMerge } from 'tailwind-merge';

function cn(...inputs: ClassValue[]) {
    return twMerge(clsx(inputs));
}

interface KnowledgePanelProps {
    chatId: number | null;
    className?: string;
}

export const KnowledgePanel: React.FC<KnowledgePanelProps> = ({ chatId, className }) => {
    const [documents, setDocuments] = useState<Document[]>([]);
    const [isUploading, setIsUploading] = useState(false);
    const [uploadProgress, setUploadProgress] = useState(0);
    const [dragActive, setDragActive] = useState(false);

    useEffect(() => {
        if (chatId) {
            fetchDocuments();
        } else {
            setDocuments([]);
        }
    }, [chatId]);

    const fetchDocuments = async () => {
        if (!chatId) return;
        try {
            const res = await documentsApi.listDocuments(chatId);
            setDocuments(res.data);
        } catch (e) {
            console.error("Failed to fetch documents", e);
        }
    };

    const handleUpload = async (files: File[]) => {
        if (!chatId || files.length === 0) return;
        setIsUploading(true);
        setUploadProgress(0);

        // Simulated progress
        const interval = setInterval(() => {
            setUploadProgress(prev => {
                if (prev >= 90) return prev;
                return prev + Math.random() * 10;
            });
        }, 400);

        try {
            await documentsApi.uploadDocuments(chatId, files);
            setUploadProgress(100);
            await fetchDocuments();
        } catch (e) {
            console.error("Upload failed", e);
        } finally {
            clearInterval(interval);
            setTimeout(() => {
                setIsUploading(false);
                setUploadProgress(0);
            }, 1000);
        }
    };

    const handleDrag = (e: React.DragEvent) => {
        e.preventDefault();
        e.stopPropagation();
        if (e.type === "dragenter" || e.type === "dragover") {
            setDragActive(true);
        } else if (e.type === "dragleave") {
            setDragActive(false);
        }
    };

    const handleDrop = (e: React.DragEvent) => {
        e.preventDefault();
        e.stopPropagation();
        setDragActive(false);
        if (e.dataTransfer.files && e.dataTransfer.files.length > 0) {
            handleUpload(Array.from(e.dataTransfer.files));
        }
    };

    const handleDelete = async (docId: number) => {
        if (!chatId) return;
        try {
            await documentsApi.deleteDocument(chatId, docId);
            await fetchDocuments();
        } catch (e) {
            console.error("Delete failed", e);
        }
    };

    // If no chat ID, show a prompt to create a chat instead of returning null
    if (!chatId) {
        return (
            <div className={cn("flex flex-col h-full bg-zinc-900", className)}>
                <div className="flex items-center justify-between px-4 py-3 border-b border-white/5 bg-zinc-950/50">
                    <div className="flex items-center space-x-2">
                        <Lucide.Database size={14} className="text-zinc-500" />
                        <span className="text-xs font-bold uppercase tracking-wider text-zinc-500">Context Knowledge</span>
                    </div>
                </div>
                <div className="p-8 text-center">
                    <Lucide.MessageSquarePlus size={24} className="mx-auto text-zinc-600 mb-2" />
                    <p className="text-xs text-zinc-400 font-medium">Start a chat to upload documents.</p>
                </div>
            </div>
        );
    }

    return (
        <div className={cn("flex flex-col h-full bg-zinc-900", className)}>
            <div className="flex items-center justify-between px-4 py-3 border-b border-white/5 bg-zinc-950/50">
                <div className="flex items-center space-x-2">
                    <Lucide.Database size={14} className="text-indigo-400" />
                    <span className="text-xs font-bold uppercase tracking-wider text-zinc-400">Context Knowledge</span>
                    <span className="bg-zinc-800 text-zinc-400 text-[10px] px-1.5 py-0.5 rounded-full">{documents.length}</span>
                </div>
            </div>

            <div className="flex-1 overflow-y-auto p-3 space-y-2 custom-scrollbar">
                {/* Compact Upload Area */}
                <div
                    className={cn(
                        "relative group border border-dashed rounded-lg flex items-center justify-center py-3 px-4 transition-all cursor-pointer",
                        dragActive ? "border-indigo-500 bg-indigo-500/10" : "border-zinc-800 hover:border-zinc-600 bg-zinc-900/50 hover:bg-zinc-900",
                        isUploading && "pointer-events-none opacity-80"
                    )}
                    onDragEnter={handleDrag}
                    onDragLeave={handleDrag}
                    onDragOver={handleDrag}
                    onDrop={handleDrop}
                >
                    <input
                        type="file"
                        multiple
                        className="absolute inset-0 w-full h-full opacity-0 cursor-pointer"
                        onChange={(e) => e.target.files && handleUpload(Array.from(e.target.files))}
                        disabled={isUploading}
                    />
                    {isUploading ? (
                        <div className="flex items-center space-x-3 w-full">
                            <Lucide.Loader2 size={16} className="animate-spin text-indigo-500 shrink-0" />
                            <div className="flex-1 h-1 bg-zinc-800 rounded-full overflow-hidden">
                                <motion.div
                                    className="h-full bg-indigo-500"
                                    initial={{ width: 0 }}
                                    animate={{ width: `${uploadProgress}%` }}
                                />
                            </div>
                            <span className="text-[10px] text-zinc-500 font-medium tabular-nums">{Math.round(uploadProgress)}%</span>
                        </div>
                    ) : (
                        <div className="flex items-center space-x-2 text-zinc-500 group-hover:text-zinc-300 transition-colors">
                            <Lucide.Plus size={16} />
                            <span className="text-xs font-medium">Add Context </span>
                        </div>
                    )}
                </div>

                {/* Document List - Compact Rows */}
                {documents.map(doc => (
                    <div key={doc.id} className="group relative flex items-center justify-between p-2 rounded-lg hover:bg-white/5 border border-transparent hover:border-white/5 transition-all">
                        <div className="flex items-center space-x-3 min-w-0">
                            <div className="w-8 h-8 rounded-md bg-zinc-800 flex items-center justify-center shrink-0 text-zinc-500">
                                <Lucide.FileText size={14} />
                            </div>
                            <div className="flex flex-col min-w-0">
                                <span className="text-xs font-medium text-zinc-300 truncate max-w-[180px]" title={doc.filename}>
                                    {doc.filename}
                                </span>
                                <div className="flex items-center space-x-2">
                                    <span className="text-[10px] text-zinc-500">{doc.chunk_count} chunks</span>
                                    <span className="text-[10px] text-zinc-600">•</span>
                                    <span className="text-[10px] text-zinc-500 uppercase">{doc.source_type.split('/')[1] || 'file'}</span>
                                </div>
                            </div>
                        </div>
                        <button
                            onClick={(e) => { e.stopPropagation(); handleDelete(doc.id); }}
                            className="p-1.5 text-zinc-500 hover:text-red-400 hover:bg-red-950/30 rounded-md opacity-0 group-hover:opacity-100 transition-all focus:opacity-100"
                            title="Remove document"
                        >
                            <Lucide.Trash2 size={14} />
                        </button>
                    </div>
                ))}

                {documents.length === 0 && !isUploading && (
                    <div className="text-center py-8 text-zinc-600">
                        <p className="text-xs">No documents indexed yet.</p>
                    </div>
                )}
            </div>
        </div>
    );
};
