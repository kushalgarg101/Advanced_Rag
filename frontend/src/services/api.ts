import axios from 'axios';

const API_BASE_URL = 'http://localhost:8000';

const api = axios.create({
    baseURL: API_BASE_URL,
});

export interface Message {
    id?: number;
    role: 'user' | 'assistant';
    content: string;
    sources?: any[];
    process_steps?: { step: string }[];
    verification_report?: any;
}

export interface Chat {
    id: number;
    title: string;
    messages: Message[];
    created_at: string;
}

export interface Document {
    id: number;
    chat_id: number;
    filename: string;
    source_type: string;
    chunk_count: number;
    created_at: string;
}

export const chatApi = {
    listChats: () => api.get<Chat[]>('/chats'),
    getChat: (id: number) => api.get<Chat>(`/chats/${id}`),
    createChat: (title: string) => api.post<Chat>('/chats', { title }),
    updateChat: (id: number, title: string) => api.put<Chat>(`/chats/${id}`, { title }),
    deleteChat: (id: number) => api.delete(`/chats/${id}`),

    // Note: SSE is handled via direct fetch in App.tsx for better control
};

export const documentsApi = {
    listDocuments: (chatId: number) => api.get<Document[]>(`/chats/${chatId}/documents`),
    uploadDocuments: (chatId: number, files: File[]) => {
        const formData = new FormData();
        files.forEach(file => {
            formData.append('files', file);
        });
        return api.post<any>(`/chats/${chatId}/documents`, formData, {
            headers: { 'Content-Type': 'multipart/form-data' },
        });
    },
    deleteDocument: (chatId: number, docId: number) => api.delete(`/chats/${chatId}/documents/${docId}`),
};
